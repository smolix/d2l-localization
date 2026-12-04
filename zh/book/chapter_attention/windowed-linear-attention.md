<!--en:2665d492-->
# 窗口注意力与线性注意力

<!--en:41521434-->
融合核函数（:numref:`sec_attention-at-scale`）消除了 $O(n^2)$ 的中间得分矩阵，但其 $\Theta(n^2 d)$ 浮点运算数与键值缓存依然随序列长度 $n$ 增长。然而，在处理 100,000 个词元的文档时，大多数词元主要依赖局部上下文，只有偶发查找才需要长程检索。

<!--en:db30ddfc-->
有两种主流架构策略将注意力的计算开销降至 $O(n)$：

<!--en:be450e5b-->
1. **滑动窗口注意力** :cite:`child2019generating,beltagy2020longformer` 将每个查询限制在最近的 $w$ 个键上，将单层计算量降至 $O(nw)$，并将键值缓存封顶在 $w$ 个词元。

<!--en:44fd3ece-->
2. **线性注意力** :cite:`Katharopoulos.Vyas.Pappas.ea.2020` 用因子化核 $\phi(\mathbf{q})^\top \phi(\mathbf{k})$ 替代 softmax 核 $\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h})$，使键与值得以累加进固定大小的 $d_h \times d_v$ 循环状态矩阵。

<!--en:535cd64b-->
这两种方法计算的函数都不同于稠密 softmax 注意力。本节分析滑动窗口如何以单跳可达性换取瓦片稀疏性，推导线性注意力的并行、循环与分块三种形式，并阐明为何因子化特征映射缺乏 softmax 的温度锐化能力。

<!--en:bb9568e1-->
## 滑动窗口注意力

<!--en:f7acf14d-->
### 带状掩码

<!--en:095cd014-->
在宽度为 $w$ 的因果*滑动窗口注意力*中，查询 $i$ 仅当 $j \le i$ 且 $i - j < w$ 时才关注键 $j$。因果性与局部性的这一合取，用至多 $nw$ 个活跃对的对角带取代了包含 $n(n+1)/2$ 个活跃对的下三角：

<!--en:f90d5f37-->
### 感受野随深度增长

<!--en:32100ae2-->
正如堆叠卷积层会随深度扩大感受野（:numref:`chap_cnn`），堆叠 $L$ 层宽度为 $w$ 的滑动窗口层使信息每层向前传播 $w - 1$ 步，理论感受野达到

<!--en:1878f4e7-->
个词元。例如，Mistral 7B v0.1 :cite:`Jiang.Sablayrolles.Mensch.ea.2023` 在 $L = 32$ 层上取 $w = 4{,}096$，跨度可达 $131{,}041$ 个词元。然而，理论可达范围不同于直接检索：全自注意力以单跳连接任意两个词元，而窗口堆叠需要跨越 $\lceil \Delta / (w - 1) \rceil$ 层顺序接力才能把信息传递距离 $\Delta$。接力信息还会逐跳稀释。:numref:`fig_window-receptive-field` 展示了最小情形：在均匀窗口平均（$w = 4$，$L = 4$）下，边界 $\Delta = 12$ 处的词元沿唯一一条四跳路径抵达，权重仅为 $(1/4)^4 = 1/256$，而在单个全局层中为 $1/13$。

<!--en:ed7cdccc-->
![堆叠窗口对比单个全局层。左：四层宽度 $w = 4$ 的窗口层下，右上角输出依赖更早位置组成的锥形区域，回溯 $\Delta = 12$ 位的输入沿唯一四跳路径（蓝）抵达，均匀注意力权重下仅占 $(1/4)^4 = 1/256$。右：单个全局层以一跳连接同一对位置，权重为 $1/13$。](../img/mdl-attention-window-receptive-field.svg)

<!--en:82b6aa27-->
### 全局层

<!--en:a67aff3c-->
为了在保留局部窗口大部分显存与算力节省的同时维持一跳长程检索，现代长上下文架构将 $r$ 个窗口层与一个全（*全局*）注意力层交错排布——例如 Gemma 3 每配置 $r = 5$ 个窗口层（$w = 1{,}024$）就插入一个全局层 :cite:`Gemma.Team.2025`。由于窗口层在生成期间只需缓存最近 $\min(n, w)$ 个键与值（:numref:`sec_kv-cache`），交错排布将总 KV 缓存缩减为全全局堆叠的

<!--en:36f18588-->
倍（对 $r = 5, w = 1{,}024$，在 $n = 8{,}192$ 时为 $\approx 27\%$，渐近趋近 $1/6$）。

<!--en:93d6aeee-->
### 融合核函数中的瓦片

<!--en:6f238f9d-->
在稠密 $n \times n$ 矩阵乘法中施加 `window_mask` 依然会算出全部 $n^2$ 个得分。要真正实现 $O(nw)$ 时间与显存，实现必须只评估活跃带——例如把查询按大小 $w$ 分块，每块仅关注当前与紧邻前一个键块（合计 $2nw$ 个得分）：

<!--en:5d535bd9-->
在 FlashAttention 或 FlexAttention :cite:`Dong.Feng.Guessous.ea.2025` 等分片 GPU 核函数中，计算按 $b \times b$ 瓦片进行（FlexAttention 默认 $b = 128$），仅当一个瓦片的*全部* $b^2$ 个元素都被掩码时才跳过它。在 $n = 2{,}048$、$b = w = 128$ 处，因果掩码访问 $T^2$ 个瓦片中的 $T(T+1)/2$ 个（$T = n/b = 16$ 时为 $53.1\%$），而滑动窗口在每个瓦片行只访问对角瓦片及其左侧相邻瓦片（共 $2T - 1 = 31$ 个瓦片，即 $12.1\%$；:numref:`fig_window-tiles`）：

<!--en:3abe58c9-->
![融合核函数在 $T = 16$ 个瓦片行上访问的瓦片。实心部分为允许的得分，方格中浅色余部表示被掩码切开但核函数仍须访问的瓦片。因果掩码（左）访问 $T(T+1)/2 = 136$ 个瓦片，仅切开对角线上的 $16$ 个。宽度 $w = b$ 的窗口（右）每行访问对角瓦片及其左邻，共 $2T - 1 = 31$ 个瓦片，且每个瓦片都被切开。](../img/mdl-attention-window-tiles.svg)

<!--en:520c915c-->
`windowed_attention` 与框架的融合滑动窗口核函数均在 float32 舍入误差内与稠密掩码定义一致：

<!--en:c89c427d-->
融合核函数为配合 `create_block_mask` 的 `flex_attention`。

<!--en:b1dc7d9b-->
融合核函数为设置 `local_window_size=(w - 1, 0)` 的 `dot_product_attention`。

<!--en:10b9afdb-->
### 窗口核函数与稠密核函数对比

<!--en:75e43f39-->
当有 $T = n / 128$ 个瓦片行时，活跃因果瓦片数与活跃窗口瓦片数（$w = b = 128$）之比为 $T(T + 1) / (2(2T - 1)) \approx T/4$，预测在 $n = 32{,}768$（$T = 256$）处有 $64\times$ 的理论瓦片缩减。我们在同一融合 bfloat16 核函数中跨 $n \in [512, 32{,}768]$（$H = 32$ 头，$d_h = 64$）对比两种掩码：

<!--en:d5394fd5-->
超过 $n \approx 2{,}048$ 后，稠密因果耗时按二次方增长，而窗口耗时按线性增长，在 $n = 32{,}768$ 处取得 $> 30\times$ 加速。这大约是瓦片计数所预测的 $64\times$ 的一半到四分之三。瓦片计数把每个被访问的瓦片视为同等工作量，因此它给出的是加速上界而非精确估计。

<!--en:0005a3d1-->
在 FlexAttention 中，宽度为 $b$ 的带状掩码访问的每个瓦片都被掩码边界切开（:numref:`fig_window-tiles`），都需要付出按元素掩码开销，而因果三角内部的瓦片则无掩码运行。

<!--en:e92c71e0-->
cuDNN 未公开其得分矩阵分片方式，因此此处假设 $b = 128$。

<!--en:245ed4f7-->
## 线性注意力

<!--en:5dddedf6-->
### 核化得分函数

<!--en:837adff3-->
*线性注意力* :cite:`Katharopoulos.Vyas.Pappas.ea.2020` 不再限制参与打分的词元对，而是用基于非负按元素特征映射 $\phi: \mathbb{R}^{d_h} \to \mathbb{R}_+^{d_h}$ 的因子化核 $K(\mathbf{q}, \mathbf{k}) = \phi(\mathbf{q})^\top \phi(\mathbf{k})$ 取代指数相似度 $\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h})$。利用矩阵乘法结合律，

<!--en:90221679-->
避开了 $n \times n$ 矩阵 $\phi(\mathbf{Q})\phi(\mathbf{K})^\top$，转而计算 $d_h \times d_v$ 汇总矩阵。在因果掩码（$s \le t$）下，将 $\phi(\mathbf{q}_t)^\top$ 提到分子分母求和号外可得

<!--en:ca86aed8-->
沿用 :citet:`Katharopoulos.Vyas.Pappas.ea.2020`，我们按元素取 $\phi(x) = \mathrm{elu}(x) + 1 > 0$（并在分母加小常数 $\epsilon = 10^{-6}$ 以防 float32 下溢）。前缀和 $(\mathbf{S}_t, \mathbf{z}_t)$ 满足线性递推

<!--en:715e1249-->
从而将因果注意力转化为一个循环神经网络：其隐藏状态是以外积更新的 $d_h \times d_v$ 联想记忆矩阵（*快速权重编程器*，:cite:`Schlag.Irie.Schmidhuber.2021`）。我们既可通过累积和（`cumsum`）并行计算 :eqref:`eq_linear-attn`，也可在 $O(d_h d_v)$ 内存中逐步循环计算：

<!--en:5dbd7fcc-->
### 分块计算

<!--en:077f177e-->
在 GPU 上训练时，`linear_attention_parallel` 物化全部 $n$ 个中间矩阵 $\mathbf{S}_t \in \mathbb{R}^{d_h \times d_v}$ 会耗费 $O(n d_h d_v)$ 显存（在 $n = 16{,}384, d_h = d_v = 64$ 时每头 256 MiB），而 `linear_attention_recurrent` 执行 $n$ 步顺序向量运算，无法充分利用 GPU 矩阵核心。将序列切分为长度为 $c$ 的块 :cite:`Yang.Wang.Shen.ea.2024` 兼顾二者之长：对起始于 $t_0$、块前状态为 $(\mathbf{S}, \mathbf{z})$ 的块，

<!--en:1ffb2719-->
使块内注意力（$c \times c$）与块间状态传播均采用稠密矩阵乘法，以 $O(nc(d_h + d_v) + n d_h d_v)$ 浮点运算运行，且仅存储 $n/c$ 个块状态：

<!--en:b56ce3a6-->
三种形式在 float32 舍入误差内给出完全相同的输出，且无论序列多长，循环状态每头仅占恒定的 16 KiB（$64 \times 64 + 64$ 个浮点数）：

<!--en:15de51ec-->
### 容量与锐度

<!--en:546a03e8-->
将任意数量的键值对压缩进 $d_h \times d_v$ 状态矩阵会付出两项根本代价：

<!--en:7f2398c8-->
1. **有限联想容量**：由于 $\phi(\mathbf{k}_s) \in \mathbb{R}_+^{d_h}$ 非负，查询唯有在键特征向量近似正交（支撑几乎不相交）时才能无串扰地分离出单个存储值，这将精确检索限制在至多 $d_h$ 个键以内。

<!--en:d4398c65-->
2. **缺乏温度锐化**：在 softmax 注意力中，将查询放大 $\beta > 1$ 倍会把得分差指数放大（$e^{\beta \Delta}$），当 $\beta \to \infty$ 时推动分布趋近独热查找。而在采用 $\phi(x) = \mathrm{elu}(x) + 1$ 的线性注意力中，将 $\mathbf{q}$ 放大较大的 $\beta$ 倍得到 $\phi(\beta \mathbf{q}) \approx \beta\, \mathrm{relu}(\mathbf{q})$，缩放因子 $\beta$ 在分子与分母之间直接相消（练习 :exref:`ex_attention-at-scale-feature-map`）：

<!--en:29ab3538-->
### 各机制下的召回表现

<!--en:e6db1d18-->
上述两项局限以及窗口的局限，在最简单的查找任务中便暴露无遗。我们存入 $N$ 个宽度为 $d_h = 64$ 的随机键值对，用其中一个存储键发起查询，当输出与正确值的内积大于与其余任何存储值的内积时记为命中。四种机制同时应答：稠密 softmax 注意力；仅能看到最近 $w = 16$ 对的窗口；采用 elu+1 特征映射的线性注意力；以及*外积状态* $\mathbf{q}^\top \sum_i \mathbf{k}_i \mathbf{v}_i^\top$（即恒等特征映射且无规范化的线性注意力）。最后一种撇开特征映射，专门展示 $d_h \times d_v$ 状态本身的容量：

<!--en:f41101d4-->
softmax 注意力在每个 $N$ 上都能找回目标对。窗口仅当目标对落在最近 $w$ 个之内时才命中，因此召回率约为 $w/N$：$N = 16$ 时满分，$N = 64$ 时降为四分之一，$N = 1{,}024$ 时仅剩百分之几。更引人注目的是 elu+1 线性注意力，它连在 $N = 16$（状态行数足足是存储对数的四倍）时都失败了：其权重无法锐化，输出接近所有存储值的平均，正确值几乎无法脱颖而出。

<!--en:39c07a5c-->
外积状态表现好得多，并清晰展现出容量极限。对查询 $\mathbf{q} = \mathbf{k}_j$，其输出为 $\|\mathbf{k}_j\|^2\, \mathbf{v}_j \approx d_h \mathbf{v}_j$ 加上来自其余对的串扰 $\sum_{i \ne j} (\mathbf{k}_j^\top \mathbf{k}_i)\, \mathbf{v}_i$。每个串扰系数幅值约为 $\sqrt{d_h}$，因此噪声相对信号之比约为 $\sqrt{(N - 1)/d_h}$。直到 $N \approx d_h$ 召回仍近乎完美，在 $N = 4 d_h$ 处跌至约三分之二，到 $N = 16 d_h$ 时彻底崩塌。softmax 注意力保留全部 $N$ 对并在任意 $N$ 下都能召回；固定大小的状态则只能在 $N$ 贴近其宽度时维持召回。

<!--en:e1c036ad-->
## 选择合适的机制

<!--en:06b82224-->
* **精确融合注意力**是中短上下文的默认方案，在 $O(n)$ 工作显存内提供精确的一跳检索。

<!--en:0d13a5f4-->
* **交错滑动窗口与全局层**是长上下文 Transformer（如 Gemma 3）的标准配置，在局部层大幅削减 KV 缓存与瓦片浮点运算，同时在周期性全局层保留一跳全局路由。

<!--en:a42e3a7f-->
* **线性注意力**需要数据相关的衰减门（以遗忘旧条目；见练习 :exref:`ex_attention-at-scale-decaying-state` 与 :numref:`chap_modern_rnn`）以及与全 softmax 层的混合交错（如 MiniMax-01，:cite:`MiniMax.2025`），才能胜任精确联想召回 :cite:`Arora.Eyuboglu.Zhang.ea.2024,Yang.Wang.Shen.ea.2024`。

<!--en:30ac03ff-->
## 小结

<!--en:1bd57f3e-->
滑动窗口注意力将每个查询限制在最近的 $w$ 个键上，将算术量降至 $O(nw)$、缓存显存降至 $O(w)$，同时跨 $L$ 层将有效感受野扩展至 $1 + L(w - 1)$ 个词元；现代长上下文模型将这些局部层与周期性全局注意力层交错以保留单跳检索。在 GPU 上，分片核函数通过跳过全被掩码的 $b \times b$ 得分瓦片实现加速（受限于边界掩码开销）。线性注意力则走代数路线，用因子化相似度核 $\phi(\mathbf{q})^\top \phi(\mathbf{k})$ 替代指数得分，将因果注意力折叠为固定 $d_h \times d_v$ 矩阵状态上的 $O(n)$ 递推，并支持按并行块训练。由于带非负特征的固定大小状态既无法通过缩放查询来锐化权重，也无法无串扰地存储超过 $O(d_h)$ 个正交键，实用的线性注意力架构都会结合数据相关衰减门与混合 softmax 层。

<!--en:2294243a-->
## 练习

<!--en:5486f914-->
1. [code] **融合核函数的瓦片**。融合核函数在 $b \times b$ 得分瓦片上运行，仅当掩码排除整个瓦片时才跳过它。令 $T = n/b$。
    1. 证明因果掩码在 $T^2$ 个瓦片中保留 $T(T+1)/2$ 个，而宽度为 $w = kb$（整数 $k < T$）的窗口保留 $T(k + 1) - k(k + 1)/2$ 个。用 `tiles_visited` 检验两项计数。当 $w$ 不是 $b$ 的整数倍时，计数如何变化？
    1. 将多篇文档打包进一条长度为 $n = 2048$ 个词元的序列，掩码如 :numref:`sec_attention-scoring-functions` 那样将因果性与“同文档”组合。在 $b = 128$ 下使用 `tiles_visited`，对比四篇各 512 词元的文档与长度分别为 1,000、600、300 和 148 词元的文档。解释为何边界未落在瓦片边界上的文档耗费更多瓦片。

<!--en:371f2083-->
1. [code] **特征映射**。`phi` 中的特征映射 $\phi(x) = \mathrm{elu}(x) + 1$ 只是众多选择之一。在 $n = 512$ 个宽度为 `d_h` 的随机查询与键上，将其与按元素施加的 $\phi(x) = \mathrm{relu}(x)$ 及 $\phi(x) = \exp(x)$ 对比。
    1. 对每种映射，计算因果线性注意力权重矩阵，其元素为
       $$\frac{\phi(\mathbf{q}_t)^\top \phi(\mathbf{k}_s)}{\sum_{s' \leq t} \phi(\mathbf{q}_t)^\top \phi(\mathbf{k}_{s'})}, \qquad s \leq t,$$
       测量它与因果 softmax 权重矩阵 `d2l.masked_softmax(Q @ K.T / math.sqrt(d_h), d2l.causal_mask(n))` 的最大绝对差值以及各行的平均熵。
    1. 在关于 $\mathbf{q}_t$ 与键 $\mathbf{k}_1, \ldots, \mathbf{k}_t$ 的什么条件下，ReLU 映射会产生未定义行？当所有元素独立服从标准正态分布时，推导第 $t$ 行发生该事件的概率，并在宽度 $64$ 与宽度 $4$ 下计算 $t = 1$ 处的概率。
    1. 正文将查询按 $\beta \in \{1, 4, 16\}$ 缩放并观察最大权重。对 ReLU 与指数映射做同样实验，改为测量平均行熵。针对三种映射各自推导 $\beta \to \infty$ 时规范化权重的极限，并解释为何它们在 softmax 变为独热之处无一能变为独热。
   :exlabel:`ex_attention-at-scale-feature-map`

<!--en:ffa857b6-->
1. **精确特征映射**。● softmax 核 $K(\mathbf{q}, \mathbf{k}) = \exp(\mathbf{q}^\top \mathbf{k} / \sqrt{d_h})$ 同样可以因子化，但需要无穷维特征。
    1. 将 $K$ 展开为泰勒级数，证明第 $p$ 阶项等于 $\phi_p(\mathbf{q})^\top \phi_p(\mathbf{k})$，其中 $\phi_p$ 是由自变量的 $p$ 重张量积构造的 $d_h^p$ 维特征映射。
    1. 在 $2$ 阶处截断级数。证明截断核对任意 $\mathbf{q}$ 与 $\mathbf{k}$ 恒正，从而 :eqref:`eq_linear-attn` 的规范化分母不会为零，并给出连结 $\phi_0$、$\phi_1$ 与 $\phi_2$ 所得特征映射的维度。对 $d_h = 64$ 与宽度 $64$ 的值，计算单精度下状态 $(\mathbf{S}, \mathbf{z})$ 的大小，以及 softmax 头的键值缓存达到相同大小时的长度 $n$。此类截断正是 Based :cite:`Arora.Eyuboglu.Zhang.ea.2024` 的特征映射。
    1. 已知对互异的 $\mathbf{x}_1, \ldots, \mathbf{x}_n$，以 $K(\mathbf{x}_i, \mathbf{x}_j)$ 为元素的 $n \times n$ 矩阵正定。证明当查询与键重合时，不存在维度 $D < n$ 的特征映射能在这些点上精确复现 $K$。

<!--en:e3fd15be-->
1. [code] **衰减状态**。● 给 :eqref:`eq_linear-attn-recurrence` 的状态引入标量衰减 $\gamma \in (0, 1)$：
   $$\mathbf{S}_t = \gamma\, \mathbf{S}_{t-1} + \phi(\mathbf{k}_t)\,\mathbf{v}_t^\top, \qquad \mathbf{z}_t = \gamma\, \mathbf{z}_{t-1} + \phi(\mathbf{k}_t).$$
    1. 证明并行形式现在以 $\gamma^{t-s}$ 加权位置 $s$ 对位置 $t$ 输出的贡献，并通过用 $\gamma$ 的幂次重缩放 `linear_attention_parallel` 的累积和来实现它。
    1. 将该衰减加入 `linear_attention_recurrent`，并验证在 $n = 512$、$\gamma = 0.99$ 下两种形式一致。
    1. 该重缩放在累积和之前将位置 $s$ 乘以 $\gamma^{-s}$。在 $\gamma = 0.9$ 与 $\gamma = 0.5$ 下，从哪个 $n$ 开始会在单精度中上溢？
    1. 将衰减加入 `linear_attention_chunked`：相对于所在块的起始位置重缩放每个位置，并以衰减递推将状态从一块传至下一块。证明不会出现大于 $\gamma^{-c}$ 的因子；在 $\gamma = 0.5$、$n = 512$、$c = 64$ 下运行并与循环形式对比。
    1. 计算 $\gamma = 0.99$ 时权重 $\gamma^{t-s}$ 跌破 $0.01$ 所需的滞后步数。某任务要求召回 $2000$ 位之前的一个词元，中间全是填充词元。解释为何没有任何固定 $\gamma$ 能同时服务好该词元与填充词元，以及由每个词元自身输入算出的衰减能如何解决这一矛盾。
   :exlabel:`ex_attention-at-scale-decaying-state`

<!--en:d968aeda-->
[讨论](https://d2l.discourse.group/t/36882)

<!--en:5c10d5ce-->
窗口、稀疏与线性注意力<br>**滑动窗口掩码 · 多跳感受野 · 瓦片稀疏性 · 核化线性注意力 · 循环与分块形式**

<!--en:d039d0df-->
::: {.slide title="为何融合精确注意力仍需 O(n²) 时间"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:d9617a11-->
- FlashAttention 消除了 HBM 中的 $O(n^2)$ 得分矩阵，但在 $n = 32{,}768$（$T = 256$ 个 $b = 128$ 瓦片行）处仍须访问 $T(T+1)/2 = \mathbf{32{,}896}$ 个瓦片，并缓存全部 $32{,}768$ 个 KV 词元。

<!--en:2069a223-->
- 要将算术量降至 $\Theta(n^2 d)$ 以下并封顶生成显存，我们必须要么**减少打分对数**（窗口：$511$ 个瓦片），要么**因子化相似度核**（线性注意力：$d_h \times d_v$ 状态）。

<!--en:c512d92b-->
::: {.slide title="通往 O(n) 注意力的两条架构路线"}

<!--en:5d233c39-->
[设计权衡]{.kicker}

<!--en:c4f28ad4-->
- **路线 1：滑动窗口注意力**：将每个查询 $i$ 限制在最近的 $w$ 个键（$i - w < j \le i$），以 $O(nw)$ 开销在局部保留精确 softmax 锐度。

<!--en:9d141887-->
- **路线 2：线性注意力**：用非负特征映射内积 $\phi(\mathbf{q})^\top\phi(\mathbf{k})$ 替代 $\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h})$，将全部历史键值折叠进固定 $d_h \times d_v$ 状态矩阵。

<!--en:4013534e-->
::: {.slide title="滑动窗口注意力：因果带状掩码"}

<!--en:b0d9df37-->
[局部注意力]{.kicker}

<!--en:2edb9e62-->
宽度为 $w$ 的因果滑动窗口允许查询 $i$ 关注键 $j$ 当且仅当 $j \le i$（因果性）且 $i - j < w$（局部性）：

<!--en:2e3195dd-->
- **布尔合取**：`window_mask(n, w)` 是 `d2l.causal_mask(n)` 与偏移约束 `i[:, None] - i[None, :] < w` 的逻辑与（`&`）。

<!--en:3838cff9-->
- **线性对数**：因果三角保留 $n(n+1)/2$ 个活跃对，滑动带至多保留 $nw$ 对（$n = 32{,}768, w = 128$ 时为 $\approx 4.2 \times 10^6$ 对比 $5.4 \times 10^8$）。

<!--en:27a1a8a5-->
::: {.slide title="跨堆叠窗口层的感受野增长"}

<!--en:74d84392-->
[多跳传播]{.kicker}

<!--en:44a7314d-->
- 堆叠 $L$ 层宽度为 $w$ 的滑动窗口每层可向后跨越 $w - 1$ 个位置：
  $$\textrm{Receptive Field}(L, w) = 1 + L(w - 1)$$

<!--en:5fa10706-->
- **理论可达对比有效衰减**：抵达距离 $\Delta$ 需跨层接力 $\lceil \Delta / (w - 1) \rceil$ 跳；在均匀窗口权重（$w = 4, L = 4$）下，$\Delta = 12$ 处的边界词元抵达权重仅为 $(1/4)^4 = 1/256$。

<!--en:19fbeaa7-->
::: {.slide title="交错排布窗口层与全局注意力层"}

<!--en:e878e77c-->
[混合长上下文架构]{.kicker}

<!--en:ac07ac06-->
- 现代长上下文 Transformer 将 $r$ 个窗口层与 $1$ 个全全局层交错排布：
  $$\frac{\textrm{Hybrid Cache}}{\textrm{All-Global Cache}} = \frac{r \min(n, w) + n}{(r + 1)\,n} \;\xrightarrow{\;n \gg w\;}\; \frac{1}{r + 1}$$

<!--en:5f253d61-->
- **Gemma 3（$r = 5, w = 1{,}024$）**：在 $n = 128\text{K}$ 处将 KV 缓存压缩至 **$17.3\%$**，同时保证每第 6 层提供一条 1 跳全局注意力通路。

<!--en:8bb505fb-->
::: {.slide title="通过分块带状评估实现 O(nw) 代价"}

<!--en:bc1cb38c-->
[分块实现]{.kicker}

<!--en:d4e67c74-->
把 `window_mask(n, w)` 传入稠密 $n \times n$ 矩阵乘法仍会计算全部 $n^2$ 个得分。要实现真正的 $O(nw)$ 时间与显存，`windowed_attention` 将查询按 $w$ 分块，每块仅与自身及前一个键块打分（$2nw$ 个得分）：

<!--en:0f2239b1-->
::: {.slide title="融合核函数如何利用块掩码瓦片稀疏性"}

<!--en:507b5f02-->
[硬件瓦片跳过]{.kicker}

<!--en:acca214e-->
- 分片 GPU 核函数（FlashAttention、flex-attention 类核函数、cuDNN）将 $n \times n$ 得分矩阵切分为 $b \times b$ 瓦片（通常 $b = 128$），**仅当瓦片中全部 $b^2$ 个元素均被掩码时**才跳过它。

<!--en:03709e14-->
- 在 $n = 2{,}048$、$b = w = 128$（$T = n/b = 16$ 个瓦片行）处：
  - **因果掩码**：访问 $256$ 个瓦片中的 $T(T+1)/2 = 136$ 个（**$53.1\%$**）。
  - **滑动窗口（$w = 128$）**：每行仅访问对角瓦片及其紧邻左瓦片：$2T - 1 = 31$ 个瓦片（**$12.1\%$**）。

<!--en:07b4d257-->
::: {.slide title="基准测试：窗口核函数对比稠密因果核函数" layout="tight"}

<!--en:56da99b6-->
[高达 32K 的挂钟缩放]{.kicker}

<!--en:2dc398dd-->
- 我们在同一编译后的 `bfloat16` 融合核函数（$H = 32, d_h = 64$）内，从 $n = 512$ 至 $n = 32{,}768$ 对稠密因果与滑动窗口（$w = 128$）计时：

<!--en:d7ba6423-->
- **线性对比二次方斜率**：$n = 2{,}048$ 以上，每当 $n$ 翻倍，稠密耗时增长四倍，窗口耗时仅线性增长（每翻倍 $2\times$）。

<!--en:37e4d4b6-->
- **$32\text{K}$ 处 $> 30\times$ 加速**：达到 $64.4\times$ 瓦片比的一半到四分之三。瓦片计数把每个访问瓦片视为等量工作，因此它是收益上界。

<!--en:6a9ac9a5-->
::: {.slide title="线性注意力：因子化相似度核"}

<!--en:eb42d192-->
[因子化核]{.kicker}

<!--en:10813951-->
- **线性注意力**（Katharopoulos 等，2020）用 $K(\mathbf{q}, \mathbf{k}) = \phi(\mathbf{q})^\top \phi(\mathbf{k})$（$\phi(x) = \mathrm{elu}(x) + 1 > 0$）取代 $\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h})$：
  $$\bigl(\phi(\mathbf{Q})\,\phi(\mathbf{K})^\top\bigr)\,\mathbf{V} \;=\; \phi(\mathbf{Q})\,\bigl(\phi(\mathbf{K})^\top \mathbf{V}\bigr)$$

<!--en:2e7187ec-->
- **结合律技巧**：先算 $\phi(\mathbf{K})^\top \mathbf{V} \in \mathbb{R}^{d_h \times d_v}$ 将开销从 $\Theta(n^2 d_h)$ 降至 **$\Theta(n d_h d_v)$**，全程无需构造 $n \times n$ 矩阵。

<!--en:632b15be-->
::: {.slide title="作为快速权重 RNN 的因果线性注意力"}

<!--en:6cf6f5bb-->
[循环矩阵状态]{.kicker}

<!--en:e39a46e9-->
- 在因果掩码（$s \le t$）下，将 $\phi(\mathbf{q}_t)^\top$ 提至求和号外，使因果线性注意力化为精确递推：
  $$\mathbf{o}_t^\top = \frac{\phi(\mathbf{q}_t)^\top \mathbf{S}_t}{\phi(\mathbf{q}_t)^\top \mathbf{z}_t + \epsilon}, \qquad \mathbf{S}_t = \mathbf{S}_{t-1} + \phi(\mathbf{k}_t)\,\mathbf{v}_t^\top$$

<!--en:818751a9-->
- **常数生成状态**：无论序列长度 $n$ 多大，$(\mathbf{S}_t, \mathbf{z}_t)$ 始终保持固定大小 $d_h d_v + d_h$（$d_h = d_v = 64$ 时 `float32` 下为 $16.25\text{ KiB}$）。

<!--en:ebf61ddf-->
::: {.slide title="代码实现并行与循环线性注意力"}

<!--en:3e003ea9-->
[两种等价求值]{.kicker}

<!--en:70efb962-->
由于状态递推 $\mathbf{S}_t = \sum_{s \le t} \phi(\mathbf{k}_s)\mathbf{v}_s^\top$ 是前缀和，我们既可通过 `cumsum` 并行计算，也可逐步顺序计算。并行（训练）形式：

<!--en:f1f2d486-->
::: {.slide title="代码实现并行与循环线性注意力（续）"}

<!--en:3e003ea9-2-->
[两种等价求值]{.kicker}

<!--en:d9e27076-->
循环（生成）形式携带一个 $(d_h, d_v)$ 状态并逐词元更新：

<!--en:47f458fd-->
::: {.slide title="分块线性注意力：硬件友好的训练"}

<!--en:2be2e366-->
[分块并行形式]{.kicker}

<!--en:dc37a9db-->
- **分块分解（Yang 等，2024）**：将序列分为 $n/c$ 个长度为 $c$（$c = 64$）的块；对起于 $t_0$、块前状态为 $(\mathbf{S}, \mathbf{z})$ 的块：
  $$\mathbf{o}_t^\top = \frac{\phi(\mathbf{q}_t)^\top \mathbf{S} + \sum_{t_0 \le s \le t} \big(\phi(\mathbf{q}_t)^\top\phi(\mathbf{k}_s)\big)\,\mathbf{v}_s^\top}{\phi(\mathbf{q}_t)^\top \mathbf{z} + \sum_{t_0 \le s \le t} \phi(\mathbf{q}_t)^\top\phi(\mathbf{k}_s) + \epsilon}$$

<!--en:11ae8593-->
- 块间（$\mathbf{Q}_p \mathbf{S}$）与块内（$\mathrm{tril}(\mathbf{Q}_p \mathbf{K}_p^\top)\mathbf{V}_c$）项均作为稠密 Tensor Core GEMM 运行，且仅存储 $n/c$ 个块状态。

<!--en:78c1bba5-->
::: {.slide title="实现并验证分块线性注意力"}

<!--en:7c74fdb6-->
[分块代码与等价性]{.kicker}

<!--en:0cab97ec-->
`linear_attention_chunked` 与另两种形式在 `float32` 精度（$\sim 10^{-7}$）内完全一致：

<!--en:9b0ee779-->
::: {.slide title="线性注意力三种执行模式对比"}

<!--en:eb93d8b3-->
[系统对比]{.kicker}

<!--en:86d14685-->
- **并行（`cumsum`）**：物化全部 $n$ 个状态矩阵（$n = 16\text{K}$ 时 $256\text{ MiB}$）；仅适合短调试序列。

<!--en:f301ba9f-->
- **循环遍历**：恒定 $16\text{ KiB}$ 状态（每步 $O(1)$）；适合逐词元生成。

<!--en:ad504271-->
- **分块（$c = 64$）**：结合 Tensor Core GEMM 与缩小 $64\times$ 的状态显存，适合快速并行训练与预填充。

<!--en:c822fc80-->
::: {.slide title="线性注意力的局限：容量与锐度"}

<!--en:beae4b52-->
[根本局限]{.kicker}

<!--en:a260c2f9-->
用有限特征映射 $\phi$ 将无界键值对历史压入固定 $d_h \times d_v$ 矩阵会带来两项根本检索代价：

<!--en:a2443622-->
- **1. 有限正交容量（$\le d_h$ 个键）**：由于 $\mathbf{S}_t = \sum_{s \le t} \phi(\mathbf{k}_s)\mathbf{v}_s^\top$ 是 $\mathbb{R}^{d_h \times d_v}$ 中的外积之和，无串扰检索 $\mathbf{v}_s$ 要求 $\phi(\mathbf{q}_t)$ 与所有 $s' \neq s$ 的 $\phi(\mathbf{k}_{s'})$ 正交——至多容纳 $d_h$ 个键。

<!--en:da78c2d3-->
- **2. 缺乏温度锐化**：在 softmax 中，放大 $\mathbf{q} \mapsto \beta \mathbf{q}$ 将得分差指数化（$e^{\beta\Delta} \to \infty$），收敛至独热查找。而对 $\phi(x) = \mathrm{elu}(x) + 1$，大 $\beta$ 给出 $\phi(\beta \mathbf{q}) \approx \beta\,\mathrm{relu}(\mathbf{q})$，$\beta$ **在分子与分母之间相消**。

<!--en:aa1a6cf0-->
::: {.slide title="工程指南：选择注意力机制"}

<!--en:79da16e4-->
[架构决策指南]{.kicker}

<!--en:611485e1-->
- **中短上下文（$n \le 32\text{K}$）**：精确融合 FlashAttention（$\Theta(n^2 d)$ 时间，完整一跳召回）。

<!--en:9aa817bd-->
- **长上下文（$n = 128\text{K}\text{--}1\text{M}$）**：滑动窗口与周期性全局层交错（如 Gemma 3 的 $5{:}1$ 方案将 KV 缓存压至 $17\%$）。

<!--en:10dee32b-->
- **常数状态流式处理**：带输入相关衰减门 $\gamma_t$ 的门控线性注意力 / 现代 RNN + 混合 softmax 层。

<!--en:0ace03ab-->
::: {.slide title="概念自测：瓦片、缓存与线性核"}

<!--en:929b7671-->
[概念自测]{.kicker}

<!--en:e2f7e05b-->
1. **亚瓦片窗口宽度**：在瓦片尺寸 $b = 128$、序列长度 $n = 2{,}048$（$T = 16$ 个瓦片行）的融合核函数中，宽度 $w = 128$ 的因果窗口访问 $2T - 1 = 31$ 个瓦片。若将窗口缩小至 $w = 32$，核函数会访问多少个 $128 \times 128$ 瓦片？

<!--en:dacbd070-->
2. **ReLU 特征映射缩放**：若在线性注意力中使用 $\phi(x) = \mathrm{relu}(x)$ 并将查询向量 $\mathbf{q}_t$ 乘以 $\beta = 16$（假设 $\phi(\mathbf{q}_t)^\top \mathbf{z}_t > 0$），注意力权重变化多少？

<!--en:d80f2efd-->
3. **二阶泰勒特征映射（Based）**：展开 $\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h}) \approx 1 + \frac{\mathbf{q}^\top\mathbf{k}}{\sqrt{d_h}} + \frac{(\mathbf{q}^\top\mathbf{k})^2}{2d_h}$ 可因子化为维度 $D = 1 + d_h + d_h^2$ 的特征映射。当 $d_h = 64$ 时，状态 $\mathbf{S}_t \in \mathbb{R}^{D \times d_v}$（$d_v = 64$）有多大？softmax KV 缓存在何序列长度 $n$ 处超过它？

<!--en:07dcea37-->
::: {.slide title="概念自测：瓦片、缓存与线性核（答案）"}

<!--en:929b7671-2-->
[概念自测]{.kicker}

<!--en:557b98b6-->
**答案**：

<!--en:bc4d5998-->
1. **仍是 $31$ 个瓦片**。因为核函数只跳过完全为空的 $128 \times 128$ 瓦片，任何 $2 \le w \le 128$ 的窗口都会跨过边界触及左邻瓦片，访问完全相同的 $2T - 1 = 31$ 个瓦片。

<!--en:31cbd9c5-->
2. **零变化**。由于 $\mathrm{relu}(16x) = 16\,\mathrm{relu}(x)$ 是一次正齐次函数，因子 $16$ 在分子与分母之间恒等相消。

<!--en:356a13ac-->
3. **$D = 1 + 64 + 4{,}096 = 4{,}161$**，因此 $\mathbf{S}_t$ 存有 $4{,}161 \times 64$ 个浮点数（fp32 下 $1.02\text{ MiB}$），在 **$n = 2{,}081$ 个词元**处与 softmax KV 缓存（每词元 $2 \times 64$ 浮点数）持平。

<!--en:7da8e1ec-->
::: {.slide title="小结：窗口注意力与线性注意力"}

<!--en:c5a222f8-->
[本节要点]{.kicker}

<!--en:51cbf751-->
| 概念 / 变体 | 数学规则 | 时间与显存开销 | 核心权衡 / 工程教训 |

<!--en:dd7faa32-->
| **因果滑动窗口** | $j \le i$ 且 $i - j < w$ | $\Theta(nwd)$ 浮点运算，$O(wd)$ 缓存 | $L$ 层经多跳接力覆盖 $1 + L(w-1)$ 词元 |

<!--en:bd018e26-->
| **混合窗口 + 全局** | 每 $1$ 个全局层配 $r$ 个窗口层 | $n \gg w$ 时缓存占比 $\to \dfrac{1}{r+1}$ | 以一小部分 KV 缓存保留 1 跳长程检索 |

<!--en:2a9e9fbf-->
| **分片块稀疏** | 仅当全部 $b^2$ 项为 `False` 时跳过 $b \times b$ 瓦片 | $w=b$ 窗口访问 $2T-1$ 对比 $T(T+1)/2$ 瓦片 | $n=32\text{K}$ 处提速 $> 30\times$；将 $w$ 与打包文档对齐瓦片大小 $b$ |

<!--en:b76af88d-->
| **线性注意力** | $\mathbf{o}_t^\top = \dfrac{\phi(\mathbf{q}_t)^\top \mathbf{S}_t}{\phi(\mathbf{q}_t)^\top \mathbf{z}_t + \epsilon}$ | $\Theta(n d_h d_v)$ 浮点运算，**$O(d_h d_v)$ 状态** | 结合律 $(\phi(\mathbf{Q})\phi(\mathbf{K})^\top)\mathbf{V} = \phi(\mathbf{Q})(\phi(\mathbf{K})^\top\mathbf{V})$ 消去 $n^2$ |

<!--en:1ed986e8-->
| **分块线性形式** | 块内 $c \times c$ + 块间 $\mathbf{Q}_p\mathbf{S}$ | $\Theta(nc d_h + n d_h d_v)$ 浮点运算 | 跑满 GPU Tensor Core 且无需存 $n$ 个完整状态矩阵 |

<!--en:42af3a35-->
| **容量与锐度** | $\operatorname{rank}(\mathbf{S}_t) \le d_h$；$\mathrm{elu}+1$ 下 $\beta$ 相消 | 至多存储 $d_h$ 个正交键 | 需配数据相关衰减门 $\gamma_t$ 与混合 softmax 层 |
