<!--en:eaf2b34b-->
# 位置信息

<!--en:81c8f7a4-->
句子“*dog bites man*”与“*man bites dog*”包含完全相同的三个词。经过 :numref:`sec_multihead-attention` 的无掩码自注意力层后，它们只会按置换后的顺序产生完全相同的输出向量，因为注意力权重仅依赖词元内容。为了区分词序，必须向表示或打分规则中注入位置信息。

<!--en:9437f17f-->
位置方案主要分为三大类：向每个词元嵌入加上位置向量 $\mathbf{p}_i$、按位置相关的角度旋转查询与键（*旋转位置编码*，RoPE），或从注意力分数中减去距离惩罚（*ALiBi*）。尽管三者在训练上下文长度内都能区分位置，但在要求外推至更长序列时表现大相径庭。我们首先形式化自注意力的置换对称性，随后在一个训练于长度 $128$、评估至长度 $512$ 的两层纯注意力字节语言模型（`TinyCharLM`）上构建并对比五种位置方案。

<!--en:d55116c7-->
## 置换等变性

<!--en:bbac62b1-->
设 $\mathbf{X} \in \mathbb{R}^{n \times d}$ 存有 $n$ 个词元向量，记 $f(\mathbf{X}) = \mathrm{softmax}(\mathbf{S})\,\mathbf{X}\mathbf{W}_v$（其中 $\mathbf{S} = \mathbf{X}\mathbf{W}_q(\mathbf{X}\mathbf{W}_k)^\top/\sqrt{d_h}$）为关闭暂退法的无掩码自注意力（:numref:`sec_multihead-attention`）。重排 $n$ 个词元对应从左侧给 $\mathbf{X}$ 乘上一个 $n \times n$ 置换矩阵 $\boldsymbol{\Pi}$。

<!--en:588907e2-->
**命题**（置换等变性）。对任意置换矩阵 $\boldsymbol{\Pi}$，均有 $f(\boldsymbol{\Pi} \mathbf{X}) = \boldsymbol{\Pi} f(\mathbf{X})$。

<!--en:1e186a78-->
**证明**。由于线性投影逐行作用，对 $\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v$ 均有 $(\boldsymbol{\Pi}\mathbf{X})\mathbf{W} = \boldsymbol{\Pi}(\mathbf{X}\mathbf{W})$。得分矩阵变为 $\boldsymbol{\Pi} \mathbf{S} \boldsymbol{\Pi}^\top$。因逐行 softmax 与行列置换可交换，$\mathrm{softmax}(\boldsymbol{\Pi} \mathbf{S} \boldsymbol{\Pi}^\top) = \boldsymbol{\Pi}\, \mathrm{softmax}(\mathbf{S})\, \boldsymbol{\Pi}^\top$。右乘置换后的值 $\boldsymbol{\Pi}\mathbf{X}\mathbf{W}_v$ 并利用 $\boldsymbol{\Pi}^\top \boldsymbol{\Pi} = \mathbf{I}$，即得 $\boldsymbol{\Pi} f(\mathbf{X})$。连结多头并逐行施加 $\mathbf{W}_o$ 保持等变性。$\blacksquare$

<!--en:a448c398-->
下面在四头 `MultiHeadAttention` 层上数值验证置换等变性：

<!--en:7794bbee-->
堆叠等变层或逐词元多层感知机均保持等变性。不过注意，*因果掩码*会打破置换对称性，因为位置 $i$ 关注 $i+1$ 个前驱——下文的 *NoPE* 正是利用了这种不对称性。

<!--en:8ed36138-->
## 绝对位置嵌入

<!--en:8953f510-->
原始 Transformer :cite:`Vaswani.Shazeer.Parmar.ea.2017` 通过在输入端给每个词元嵌入 $\mathbf{x}_i$ 加上位置向量 $\mathbf{p}_i \in \mathbb{R}^d$（$\mathbf{P}$ 的第 $i$ 行）来打破置换对称性：打乱词元会将 $\mathbf{X} + \mathbf{P}$ 映为 $\boldsymbol{\Pi}\mathbf{X} + \mathbf{P} \neq \boldsymbol{\Pi}(\mathbf{X} + \mathbf{P})$。

<!--en:f0d50527-->
### 学得的位置

<!--en:7382974a-->
BERT :cite:`Devlin.Chang.Lee.ea.2018` 与 GPT-2 :cite:`Radford.Wu.Child.ea.2019` 等模型将 $\mathbf{P} \in \mathbb{R}^{L_{\max} \times d}$ 视作可训练嵌入表，直到固定最大长度 $L_{\max}$ 为止每个位置各占一行参数。由于超出训练上下文长度的行从未收到梯度，学得的位置表无法外推至未见过的位置。

<!--en:b383b8bf-->
### 正弦编码

<!--en:66cb9e89-->
为了在无学习参数的情况下为任意长度定义位置向量，:citet:`Vaswani.Shazeer.Parmar.ea.2017` 以 $d/2$ 个按几何级数排布的频率 $\omega_m = 10000^{-2m/d}$ 的正弦与余弦填充 $\mathbf{P}$ 的第 $i$ 行：

<!--en:aa50e297-->
随着 $\omega_m$ 从每词元 $1$ 弧度（$m = 0$）递减至 $10^{-4}$（$m = d/2 - 1$），各列对充当二进制计数器的连续类比：低索引列高频振荡以区分相邻位置，高索引列则在广阔区域内缓慢变化。

<!--en:bcda5c59-->
将完整的 $60 \times 32$ 编码矩阵 `P` 绘制成热力图，可见左侧快速振荡的高频对如何平滑过渡到右侧缓慢变化的低频对，恰似整数计数器的二进制各位：

<!--en:69b3a8eb-->
### 作为旋转的正弦编码

<!--en:d9fb6f03-->
由三角函数的和角恒等式，将位置 $i$ 平移偏移量 $\delta$ 等价于对每个频率对 $(2m, 2m+1)$ 施加一个仅依赖 $\delta$ 的 $2 \times 2$ 旋转：

<!--en:ff9ec4d9-->
然而，由于 $\mathbf{p}_i$ 是*加*到 $\mathbf{x}_i$ 上的，记 $\mathbf{A} = \mathbf{W}_q \mathbf{W}_k^\top / \sqrt{d_h}$，双线性注意力分数会展开为四项：

<!--en:cff8dc2e-->
两个交叉项将内容与*绝对*位置耦合在一起（当 $i$ 与 $j$ 同步平移时会变化），甚至连 $\mathbf{p}_i^\top \mathbf{A}\, \mathbf{p}_j$ 也唯有当 $\mathbf{A}$ 是由 $2 \times 2$ 缩放旋转块构成的块对角矩阵时才纯粹依赖 $j - i$（练习 :exref:`ex_positional-information-additive-codes`）。

<!--en:31aead68-->
## 旋转位置编码

<!--en:c5810dcc-->
*旋转位置编码*（RoPE）:cite:`Su.Lu.Pan.ea.2021` 以*乘法*方式对查询与键施加位置变换，使每个得分严格仅依赖相对偏移 $j - i$：

<!--en:5fdb4a90-->
要求 $\mathbf{R}_i^\top \mathbf{R}_j = \mathbf{R}_{j-i}$ 且 $\mathbf{R}_0$ 满秩会推出：(1) $\mathbf{R}_0 = \mathbf{I}$（由 $\mathbf{R}_0^\top \mathbf{R}_0 = \mathbf{R}_0$）；(2) $\mathbf{R}_i^\top \mathbf{R}_i = \mathbf{I}$，因此每个 $\mathbf{R}_i$ 都是正交且保范数的；(3) $\mathbf{R}_{i+j} = \mathbf{R}_i \mathbf{R}_j$，从而 $\mathbf{R}_i = \mathbf{R}_1^i$。在恰当的标准正交基（可吸收进 $\mathbf{W}_q, \mathbf{W}_k$）下，任意正交矩阵 $\mathbf{R}_1$ 都分解为 $2 \times 2$ 平面旋转。RoPE 将每个查询与键的 $d_h$ 个坐标划分为 $d_h/2$ 对，并在位置 $i$ 处将第 $m$ 对旋转 $i\omega_m$，其中 $\omega_m = 10000^{-2m/d_h}$（:numref:`fig_rope-rotation`）：

<!--en:5c2cf492-->
值向量不作旋转，确保层的输出对全局位置平移保持不变。RoPE 已成为现代开源权重语言模型的标准位置编码。

<!--en:71e13ed8-->
![旋转位置编码（旋转嵌入）将查询与键的每个二维特征对旋转与位置成正比的角度。将两个位置同时平移相同距离（此处为 3）会使两个向量同步旋转，两者夹角（两图中均为 $2\theta + \varphi$）及注意力分数保持不变。其中 $\theta = \omega_m$ 为第 $m$ 对每位置转过的角度，$\varphi$ 为未旋转查询与键之间的夹角。](../img/mdl-attention-rope-rotation.svg)

<!--en:ebe96f42-->
将所有位置平移任意偏移量后，RoPE 得分在 float32 舍入误差内完全不变，而加性正弦得分因 :eqref:`eq_pos-four-terms` 中的内容–位置交叉项而发生 $O(1)$ 变化：

<!--en:8af2b07b-->
## 距离惩罚与无位置编码

<!--en:34a5e94e-->
另外两种方案完全不改动词元、查询与键向量：

<!--en:20be502d-->
* **ALiBi**（*Attention with Linear Biases*，:cite:`Press.Smith.Lewis.2022`）直接从头 $h \in \{1, \ldots, H\}$ 的因果注意力分数中减去线性距离惩罚：

  $$
  \mathrm{score}_{ij} = \frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_h}} - m_h\,(i - j), \qquad m_h = 2^{-8h/H}.
  $$
  :eqlabel:`eq_alibi-def`

  几何斜率 $m_h$（例如 $H = 4$ 时为 $1/4, 1/16, 1/64, 1/256$）为不同头赋予不同的近因视界，且无需固定表长。

<!--en:e425cbf7-->
* **NoPE**（*No Positional Encoding*，:cite:`Kazemnejad.Padhi.Ramamurthy.ea.2023`）完全不添加任何位置信号，仅依靠因果掩码（在位置 $i$ 暴露 $i + 1$ 个键）打破置换对称性。

<!--en:9d2f8ab2-->
## 超越训练长度的外推

<!--en:8fa07ec4-->
为了对比这五种方案在分布内以及外推至更长上下文时的表现，我们在长度 $L = 128$ 字节上训练，并在长度 $128$、$256$ 与 $512$ 上评估困惑度。

<!--en:10838bd3-->
### 语言模型 TinyCharLM

<!--en:a32739ea-->
`TinyCharLM` 将 256 个字节值嵌入到宽度 $d = 128$，施加两个因果自注意力块（$H = 4$ 个宽度为 $d_h = 32$ 的头，不含多层感知机或规范化层，使位置信息仅经由 `pos` 进入），再通过绑定嵌入权重投影回字节 logit（未规范化对数概率） :cite:`Press.Wolf.2017`。

<!--en:bc8f79b0-->
在 `embed` 中，正弦表按 $1/\sqrt{d}$ 缩放，使其元素尺度与 $\mathcal{N}(0, 0.02^2)$ 词元嵌入匹配，且不改变绑定输出 logit：

<!--en:ad338f01-->
在 `attend` 中，RoPE 旋转查询与键，而 ALiBi 向 softmax 前得分加上距离偏置 $-m_h(i - j)$：

<!--en:060eb7bf-->
### 实验

<!--en:336100b8-->
我们在 `d2l.WikiText103`（:numref:`subsec_tinylm`）的 128 字节窗口上，为每种方案用三个种子各训练 $3{,}000$ 步 AdamW。

<!--en:9d0ab10b-->
我们在重新分组为 $n \in \{128, 256, 512\}$ 窗口的同一批验证字节上评估验证困惑度，并与闭式字节二元语法基线对比。

<!--en:f4880414-->
为锚定这些数值，我们基于训练语料上经拉普拉斯平滑的经验转移计数，在同一批验证窗口上计算精确的字节级二元语法困惑度：

<!--en:cd2e6a1f-->
在训练长度（$n = 128$）处，RoPE 取得最低困惑度（$7.3$），领先学得位置（$9.6$）、正弦编码（$9.7$～$9.8$）与 ALiBi（$9.9$～$10.0$），四者均优于字节二元语法基线（$11.6$）；而 NoPE 在这个小型两块模型上停留在二元语法水平。

<!--en:4bcb9820-->
在 $n = 512$ 处，表示遇到越界值的三种方案均急剧退化：学得嵌入命中未训练行（$128$～$511$），正弦慢频列取到未见过的值，RoPE 的低频对旋转到训练中从未见过的角度。ALiBi 的困惑度则平稳保持在 $9.9$。为了查明原因，我们测量 ALiBi 四个头落在距离 $\ge 128$ 的键上的注意力权重占比，并与硬屏蔽所有距离 $\ge 128$ 的键作对比：

<!--en:9876812d-->
我们通过 `WindowedALiBi` 直接证实这一点：它复制训练好的 ALiBi 权重，并在长度 $T = 512$ 上评估时硬屏蔽所有距离 $\ge 128$ 的键（`window=train_len`）：

<!--en:7a33f43c-->
移除所有距离 $\ge 128$ 的键后，ALiBi 的困惑度丝毫未变：陡峭头本就忽略远距键，缓和头则计算宽近因加权平均，从 128 之外的字节中毫无收获。由此可见，平坦的外推曲线说明方案在远距键上*没有崩溃*，而未必说明它从中提取了长程信息。

<!--en:a0e5a8a0-->
### 扩展已训练模型的上下文

<!--en:3430fec0-->
RoPE 为何在训练长度 $L = 128$ 之外失效，又该如何修复？对头宽度 $d_h = 32$，$16$ 个坐标对的周期为 $2\pi / \omega_m = 2\pi \cdot 10000^{m/16}$。前 $6$ 个*快频*对周期 $\le 112 < 128$，在训练窗口内早已转完完整圆周；其余 $10$ 个*慢频*对周期从 $199$ 到 $35{,}000$，在 $n = 512$ 处会转入未曾见过的角度区域。

<!--en:16186e4c-->
*位置插值* :cite:`Chen.Wong.Chen.ea.2023` 将所有角度按 $128 / 512 = 1/4$ 缩放，把新上下文范围映射回已训练区间 $[0, 128)$。但未经微调就缩放快频对会破坏区分相邻字节所需的局部相位差。保持快频对不变而*仅*缩放慢频对——正是 *YaRN* :cite:`Peng.Quesnelle.Fan.ea.2024` 与 *NTK 感知缩放*（增大基频 $b \mapsto b\, s^{d_h/(d_h - 2)}$）的核心思想——无需任何训练开销即可挽回绝大部分外推困惑度：

<!--en:ec44e8a7-->
仅重缩放慢频对就能在不更新任何权重的情况下，将长度 512 的困惑度从约 $27$ 降至约 $9$，随后在目标长度上短暂微调即可消除剩余差距（练习 :exref:`ex_positional-information-position-interpolation`）。

<!--en:30ac03ff-->
## 小结

<!--en:767d02ff-->
无掩码自注意力具有置换等变性，对任意词元置换 $\boldsymbol{\Pi}$ 均满足 $f(\boldsymbol{\Pi} \mathbf{X}) = \boldsymbol{\Pi} f(\mathbf{X})$。加性位置嵌入（学得或正弦）在输入端打破了这种对称性，却引入与绝对索引绑定的内容–位置交叉项，且在超出训练长度时退化。要求注意力分数严格仅依赖相对偏移 $j - i$ 迫使查询与键采用正交平面旋转（*RoPE*），而 *ALiBi* 则减去逐头线性距离惩罚 $-m_h(i - j)$。在训练窗口之外，RoPE 的退化专门发生在波长超过训练长度的低频坐标对上；选择性插值这些慢频对同时保持高频对不变，即可恢复长上下文性能。

<!--en:2294243a-->
## 练习

<!--en:f3b22fbe-->
1. **不同位置，不同编码**。设 $\mathbf{p}_i$ 为宽度 $d$、频率 $\omega_m = 1/10000^{2m/d}$ 的正弦表 :eqref:`eq_sinusoidal-def` 的第 $i$ 行。
    1. 证明
       $$\mathbf{p}_i^\top \mathbf{p}_{i+\delta} = \sum_{m=0}^{d/2-1} \cos(\delta\,\omega_m),$$
       据此推导 $\|\mathbf{p}_i - \mathbf{p}_{i+\delta}\|^2$，并得出结论：两者均仅依赖偏移量 $\delta$。
    1. 由此推出，$\mathbf{p}_i = \mathbf{p}_{i'}$ 当且仅当对每个 $m$ 均有 $(i - i')\,\omega_m$ 为 $2\pi$ 的整数倍，因此无论 `max_len` 取何值，任意两个不同的整数位置都不会共享同一行。
    1. 最快对的周期为 $2\pi$，因此在接近 $2\pi$ 倍数的整数偏移处会近似重复。找出满足 $\delta < 512$ 且其角度最接近 $2\pi$ 倍数的偏移，并给出残余角度。对 $d = 32$，将该偏移处的 $\|\mathbf{p}_i - \mathbf{p}_{i+\delta}\|$ 与 $\delta = 1$ 处的值对比，指出哪些频率对拉开了这两个近似重复位置，并将答案与 :numref:`subsec_pos-sinusoidal` 中的二进制计数联系起来。
   :exlabel:`ex_positional-information-distinct-positions-distinct-codes`

<!--en:0de0f84e-->
1. **得分中的加性编码**。采用 :numref:`subsec_pos-sinusoidal` 的加性编码时，首层注意力头按 :eqref:`eq_pos-four-terms` 的四项对位置 $i$ 与 $j$ 的输入打分，其中 $\mathbf{A} = \mathbf{W}_q \mathbf{W}_k^\top / \sqrt{d_h}$。
    1. 设 $\mathbf{J}$ 为平面逆时针旋转 $\pi/2$ 的矩阵。利用 :eqref:`eq_sinusoidal-rotation` 证明：当 $\mathbf{A}$ 是由每频率对一个 $2 \times 2$ 块 $a_m \mathbf{I} + b_m \mathbf{J}$ 构成的块对角矩阵时，位置–位置项 $\mathbf{p}_i^\top \mathbf{A}\, \mathbf{p}_j$ 仅依赖 $j - i$。练习 :exref:`ex_positional-information-distinct-positions-distinct-codes` 处理的是 $\mathbf{A} = \mathbf{I}$ 的情形。接着证明，只要 $\mathbf{A}$ 中存在单个耦合两个不同频率对的非零元素，该性质就会被破坏。
    1. 确定内容–位置项 $\mathbf{x}_i^\top \mathbf{A}\, \mathbf{p}_j$ 在 $j$ 任意平移下保持不变的条件。据此解释 :numref:`subsec_pos-rope` 平移测试中加性编码的得分变化，以及为何 RoPE 不存在内容–位置项。
   :exlabel:`ex_positional-information-additive-codes`

<!--en:b50c4679-->
1. [code] **外推在何处失效**。:numref:`subsec_pos-experiment` 中上下文长度 512 处的困惑度是对每条序列所有位置的损失取平均。
    1. 数值验证五种模型各自在长度 512 序列的位置 0 到 127 处的 logit，在浮点舍入误差内与仅由其前 128 个词元算出的 logit 完全一致。`TinyCharLM` 的哪两条性质对每种方案都保证了这一点？
    1. 计算五种模型在长度 512 序列每个位置上的验证损失，按每 16 个位置窗口取平均并绘制损失随位置的变化曲线。对每种方案，曲线在何处偏离位置 128 以下的水平？损失是在位置 128 处跳变还是逐步增长？
    1. 通过在重写 `attend` 的子类中为因果掩码添加带状约束，将 `models['rope']` 的每个查询限制在最近的 128 个键（含自身），复制训练好的权重并重复测量。将位置 128 之后的窗口化曲线与 128 之前的无窗口曲线对比。超过 127 的偏移是否解释了 RoPE 在上下文 512 处的退化？
   :exlabel:`ex_positional-information-where-extrapolation-fails`

<!--en:dcdade14-->
1. **保持对称性的偏置**。● 设在 softmax 之前向证明中的得分矩阵 $\mathbf{S}$ 加上固定矩阵 $\mathbf{B} \in \mathbb{R}^{n \times n}$，使自注意力层（:numref:`sec_multihead-attention`）计算 $\mathrm{softmax}(\mathbf{S} + \mathbf{B})\, \mathbf{X}\mathbf{W}_v$。
    1. 证明对任意满足 $\boldsymbol{\Pi}^\top \mathbf{B} \boldsymbol{\Pi} = \mathbf{B}$ 的置换矩阵 $\boldsymbol{\Pi}$，置换等变性命题依然成立。
    1. 找出对所有置换都满足该条件的全部矩阵 $\mathbf{B}$，并描述每一种如何改变注意力权重。
    1. 去掉因果掩码后，:eqref:`eq_alibi-def` 的 ALiBi 偏置对称扩展为 $B_{ij} = -m_h\,|i - j|$。确定保持该矩阵不变的置换，并说明这对仅接收该偏置而无其他位置信号的无掩码层意味着什么。解释为何 :eqref:`eq_alibi-def` 中的因果 ALiBi 不具备这种对称性。

<!--en:2d2411b9-->
1. **RoPE 中的偏移偏好**。● 将查询 $\mathbf{q}$ 与键 $\mathbf{k}$ 拆分为 :eqref:`eq_rope-def` 作用的 $d_h/2$ 个二维对 $\mathbf{q}^{(m)}, \mathbf{k}^{(m)} \in \mathbb{R}^2$，记 $\delta = j - i$ 为键位置 $j$ 相对查询位置 $i$ 的偏移。
    1. 证明 RoPE 得分 :eqref:`eq_rope-goal` 等于
       $$\sum_{m=0}^{d_h/2-1} \|\mathbf{q}^{(m)}\|\, \|\mathbf{k}^{(m)}\| \cos(\delta\,\omega_m - \psi_m),$$
       其中 $\psi_m$ 为从 $\mathbf{k}^{(m)}$ 到 $\mathbf{q}^{(m)}$ 的夹角（即 :numref:`fig_rope-rotation` 中的 $\varphi$ 取反号）。
    1. 选择角度 $\psi_m$ 使每一对都在偏移 $\delta = -1$（前一词元）处达到最大值。设所有乘积 $\|\mathbf{q}^{(m)}\|\, \|\mathbf{k}^{(m)}\|$ 均等于 $c$，证明作为 $\delta$ 的函数，该得分等于宽度为 $d_h$ 的正弦表在练习 :exref:`ex_positional-information-distinct-positions-distinct-codes` 中的点积 $\mathbf{p}_i^\top \mathbf{p}_{i+\delta}$ 平移后的 $c$ 倍。
    1. 取 $d_h = 32$ 与位置 127 处的查询（关注偏移 $\delta = -127, \ldots, 0$）。令注意力 logit 等于上述得分（因子 $1/\sqrt{d_h}$ 吸收进 $c$）。找出使偏移 $-1$ 获得一半 softmax 权重的 $c$，并辨明与它竞争最激烈的偏移。哪些频率对决定了 $-1$ 处得分与其近邻得分之间的差距？
   :exlabel:`ex_positional-information-offset-preference-rope`

<!--en:317a171f-->
1. [extended] **位置插值**。● :numref:`subsec_pos-context-extension` 的最后一个代码单元在不做任何训练的情况下重缩放了已训练 RoPE 模型的角度。本题解释该结果，补充 NTK 感知缩放的基频变更，并用微调补全方案。
    1. 证明在训练偏移 0 到 127 内完成整周旋转的频率对，在模 $2\pi$ 意义下早已以不超过 $\omega_m/2$ 的误差遇到过任意更长偏移产生的所有角度。对 $d_h = 32$，分别计算重缩放前、按 $128/512$ 均匀重缩放后以及仅重缩放周期大于 128 位置的频率对后，练习 :exref:`ex_positional-information-offset-preference-rope` 中偏移 $-1$ 处得分与其近邻得分之差，并将结果与代码单元中上下文 128 处的困惑度联系起来。
    1. 证明基频 $b' = b\, s^{d_h/(d_h-2)}$ 保持 $\omega_0$ 不变并将 $\omega_{d_h/2-1}$ 除以 $s$。针对 $s = 4$ 将 `models['rope']` 的 `rope_base` 设为该基频，不经训练直接在 128、256 与 512 上评估，并与代码单元中的两种重缩放对比。
    1. 分别从训练好的 `models['rope']` 副本出发，采用代码单元中的两种重缩放方案，在 `d2l.WikiText103(batch_size=16, num_steps=512)` 上以长度 512 微调几百步。重新在 128、256 与 512 上评估，并与未缩放模型以及 :numref:`subsec_pos-experiment` 中的 ALiBi 模型在相同长度下对比。
   :exlabel:`ex_positional-information-position-interpolation`

<!--en:b1c6e1ed-->
[讨论](https://d2l.discourse.group/t/36771)

<!--en:5b235496-->
位置信息：正弦、学得、RoPE 与 ALiBi<br>**置换等变性 · 绝对嵌入 · 旋转位置编码（RoPE）· ALiBi 与 NoPE · 长度外推**

<!--en:7169724b-->
::: {.slide title="为何仅靠自注意力对词序盲视"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:04bc160b-->
- **顺序盲性**：句子“*dog bites man*”与“*man bites dog*”包含相同三个词；经无掩码自注意力处理后，它们只会在置换后的位置上产生完全相同的输出向量。

<!--en:7ffa190c-->
- **长度外推挑战**：GPT-2 small 等模型学习一张含 $1{,}024$ 个位置向量的固定查找表——第 $1{,}025$ 个词元没有训练过的表示。

<!--en:75d51c34-->
- **目标**：注入能保持相对距离并可泛化至训练上下文长度之外的位置信息。

<!--en:5339050d-->
::: {.slide title="定理：无掩码自注意力是置换等变的"}

<!--en:2eb43f08-->
[置换对称性]{.kicker}

<!--en:8d858e88-->
- **置换等变性**：对任意 $n \times n$ 置换矩阵 $\boldsymbol{\Pi}$（$\boldsymbol{\Pi}^\top \boldsymbol{\Pi} = \mathbf{I}$）：
  $$f(\boldsymbol{\Pi}\mathbf{X}) = \boldsymbol{\Pi} f(\mathbf{X})$$

<!--en:4d6468e6-->
- **四步机理**：逐行投影与 $\boldsymbol{\Pi}$ 可交换，得分变为 $\boldsymbol{\Pi}\mathbf{S}\boldsymbol{\Pi}^\top$，逐行 softmax 保持 $\boldsymbol{\Pi}\mathbf{A}\boldsymbol{\Pi}^\top$，再乘以 $\boldsymbol{\Pi}\mathbf{V}$ 时 $\boldsymbol{\Pi}^\top\boldsymbol{\Pi} = \mathbf{I}$ 相消。

<!--en:06011a8a-->
- **深度不变性**：堆叠任意层数的无掩码注意力与多层感知机都保持置换等变性。

<!--en:916900c4-->
::: {.slide title="用代码验证置换等变性"}

<!--en:7484a6ca-->
[实验检验]{.kicker}

<!--en:5b455e43-->
将 $8$ 个随机词元向量在随机置换前后送入 $4$ 头 `MultiHeadAttention` 层，输出在 `float32` 舍入误差内完全一致：

<!--en:0a33d6a6-->
注意，即使没有任何位置向量（**NoPE**），**因果掩码**也会打破置换对称性，因为查询 $i$ 在 $i + 1$ 个前驱上取平均。

<!--en:be01a357-->
::: {.slide title="绝对位置嵌入：学得查找表"}

<!--en:542058a6-->
[绝对编码]{.kicker}

<!--en:5b60b768-->
- **在输入处打破对称**：给每个词元 $\mathbf{x}_i$ 加上位置向量 $\mathbf{p}_i \in \mathbb{R}^d$（$\mathbf{P}$ 的第 $i$ 行）打破等变性：
  $$\boldsymbol{\Pi}\mathbf{X} + \mathbf{P} \neq \boldsymbol{\Pi}(\mathbf{X} + \mathbf{P})$$

<!--en:832853f3-->
- **学得位置表（BERT、GPT-2）**：将 $\mathbf{P} \in \mathbb{R}^{L_{\max} \times d}$ 视作自由参数矩阵。

<!--en:d32a8900-->
- **零梯度外推失效**：在长度 $L = 128$ 上训练时，第 $128, \ldots, L_{\max}-1$ 行收到零梯度，始终停留在随机噪声。

<!--en:7107bb2b-->
::: {.slide title="跨频率的正弦位置编码"}

<!--en:385c3c56-->
[确定性绝对编码]{.kicker}

<!--en:07d2de36-->
- Vaswani 等（2017）用 $d/2$ 个几何间隔频率 $\omega_m = 10000^{-2m/d}$ 的正弦与余弦填充 $\mathbf{P} \in \mathbb{R}^{n \times d}$ 的第 $i$ 行：
  $$p_{i, 2m} = \sin(i\,\omega_m)$$
  $$p_{i, 2m+1} = \cos(i\,\omega_m)$$

<!--en:a76addc7-->
- **几何波长**：周期 $2\pi / \omega_m$ 从 $2\pi \approx 6.28$ 词元（$m = 0$）递增至 $2\pi \times 10^4$ 词元（$d = 32$ 在 $m = d/2 - 1$ 处约 $35{,}000$）。

<!--en:a9bd3a1d-->
::: {.slide title="作为连续二进制计数器的正弦波"}

<!--en:50843f62-->
[多尺度几何]{.kicker}

<!--en:5d4fefb7-->
- **连续二进制计数器**：在二进制中，最低位每步翻转一次，次低位每 $2$ 步翻转一次，再下一位每 $4$ 步。正弦列对在单位圆上以平滑方式做同样的事。

<!--en:ca38b7ce-->
- **纯偏移内积**：任意两行正弦编码的点积仅依赖它们的相对偏移 $\delta$：
  $$\mathbf{p}_i^\top \mathbf{p}_{i+\delta} = \sum_{m=0}^{d/2-1} \cos(\delta\,\omega_m)$$

<!--en:5769ecc9-->
::: {.slide title="作为 2×2 平面旋转的位置平移"}

<!--en:1c761583-->
[三角平移恒等式]{.kicker}

<!--en:0920a24c-->
- **线性偏移算子**：由和角恒等式，平移 $i \mapsto i + \delta$ 施加一个*仅*依赖 $\delta$ 的 $2 \times 2$ 旋转：
  $$\begin{bmatrix} \cos(\delta \omega_m) & \sin(\delta \omega_m) \\ -\sin(\delta \omega_m) & \cos(\delta \omega_m) \end{bmatrix} \begin{bmatrix} \sin(i \omega_m) \\ \cos(i \omega_m) \end{bmatrix} = \begin{bmatrix} p_{i+\delta, 2m} \\ p_{i+\delta, 2m+1} \end{bmatrix}$$

<!--en:0a82d622-->
- **相对偏移内嵌于 $\mathbf{P}$**：对每个频率对 $m$，$i + \delta$ 处的编码都是 $i$ 处编码的固定线性旋转。

<!--en:b6e30302-->
::: {.slide title="为何相加位置向量会污染得分"}

<!--en:80cb6803-->
[四项展开]{.kicker}

<!--en:e5f0f791-->
- **展开 $(\mathbf{x}_i + \mathbf{p}_i)^\top \mathbf{A}\,(\mathbf{x}_j + \mathbf{p}_j)$**（$\mathbf{A} = \mathbf{W}_q \mathbf{W}_k^\top / \sqrt{d_h}$）产生四个双线性项。

<!--en:4883efba-->
- **绝对交叉项耦合**：交叉项 $\mathbf{x}_i^\top \mathbf{A}\,\mathbf{p}_j$ 与 $\mathbf{p}_i^\top \mathbf{A}\,\mathbf{x}_j$ 将词元内容与*绝对*位置向量直接耦合，每当 $i$ 与 $j$ 同步平移时都会改变。

<!--en:5edffb21-->
- **跨频率混合**：当 $\mathbf{A}$ 混合不同频率对时，连 $\mathbf{p}_i^\top \mathbf{A}\,\mathbf{p}_j$ 也会丧失平移不变性。

<!--en:3d021a65-->
::: {.slide title="从相对偏移不变性推导 RoPE"}

<!--en:973e861d-->
[旋转位置编码（RoPE）]{.kicker}

<!--en:07b02b83-->
**旋转位置编码**（Su 等，2021）不再向 $\mathbf{x}_i$ 加上 $\mathbf{p}_i$，而是通过矩阵 $\mathbf{R}_i$ 以*乘法*方式变换查询与键，使每个内积仅依赖 $j - i$：

<!--en:766f7427-->
- **1. 零点为单位阵（$i = j = 0$）**：$\mathbf{R}_0^\top \mathbf{R}_0 = \mathbf{R}_0$；要求满秩迫使 $\mathbf{R}_0 = \mathbf{I}$。

<!--en:73702c1b-->
- **2. 正交性（$i = j$）**：$\mathbf{R}_i^\top \mathbf{R}_i = \mathbf{R}_0 = \mathbf{I}$，因此每个 $\mathbf{R}_i$ 正交且保持查询/键范数。

<!--en:220abbf2-->
- **3. 群同态**：$\mathbf{R}_{-i} = \mathbf{R}_i^\top$ 且 $\mathbf{R}_{i+j} = \mathbf{R}_i \mathbf{R}_j$，迫使 $\mathbf{R}_i = \mathbf{R}_1^i$（单个正交生成元 $\mathbf{R}_1$ 的幂，分解为 $2 \times 2$ 平面旋转）。

<!--en:adbef69c-->
::: {.slide title="RoPE：块对角 2×2 平面旋转"}

<!--en:1f4fdb09-->
[RoPE 的几何]{.kicker}

<!--en:03977158-->
- 将 $\mathbf{q}, \mathbf{k} \in \mathbb{R}^{d_h}$ 划分为 $d_h/2$ 个坐标对 $(2m, 2m+1)$，在位置 $i$ 处将第 $m$ 对旋转角度 $i\,\omega_m$（$\omega_m = 10000^{-2m/d_h}$）：
  $$R(i\omega_m) = \begin{bmatrix} \cos(i\omega_m) & -\sin(i\omega_m) \\ \sin(i\omega_m) & \cos(i\omega_m) \end{bmatrix}$$

<!--en:cdc192dd-->
- **平移不变性**：将两个位置同移 $+3$ 会将 $\mathbf{q}$ 与 $\mathbf{k}$ 旋转完全相同的角度 $3\omega_m$，保持两者夹角（及点积）不变。

<!--en:efdf3e51-->
- **值保持不旋转**：仅旋转查询与键，使值向量保持平移不变。

<!--en:7456c787-->
![RoPE 按与位置成正比的角度旋转每个二维特征对，在平移下保持相对夹角不变。](../img/mdl-attention-rope-rotation.svg){.nostretch width=100%}

<!--en:fce52cc3-->
::: {.slide title="实现 RoPE 并测试平移不变性"}

<!--en:8e3495db-->
[代码与验证]{.kicker}

<!--en:a2f437e0-->
- `rope` 拆分偶数（`0::2`）与奇数（`1::2`）坐标，用转为 `x.dtype` 的 `float32` 角度施加 $2 \times 2$ 旋转，再交错拼回。

<!--en:60825335-->
- 将全部 $32$ 个位置平移 $1$、$17$ 或 $480$ 时，RoPE 得分仅产生 `float32` 舍入误差（$\sim 10^{-6}$ 至 $10^{-5}$），而加性正弦得分变化高达 $2.7$。

<!--en:12c12710-->
::: {.slide title="距离惩罚 ALiBi 与无编码 NoPE"}

<!--en:a58c6a2f-->
[替代方案]{.kicker}

<!--en:97ca71f3-->
- **ALiBi（Press 等，2022）**：在头 $h$ 的 softmax 前因果得分中减去线性距离惩罚：
  $$\mathrm{score}_{ij}^{(h)} = \frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_h}} - m_h\,(i - j), \quad m_h = 2^{-8h/H}$$

<!--en:f7b00ff2-->
- **多视界斜率**：陡峭头（$m_1 = 1/4$）聚焦局部，缓和头（$m_4 = 1/256$）广泛整合。

<!--en:6642e74d-->
- **NoPE（Kazemnejad 等，2023）**：纯粹依靠因果掩码（位置 $i$ 暴露 $i + 1$ 个键）打破对称性。

<!--en:d2cd6ea1-->
::: {.slide title="TinyCharLM 中的五种位置方案"}

<!--en:d1dbc8f7-->
[实验架构]{.kicker}

<!--en:02e9aeb1-->
- **基准模型（`TinyCharLM`）**：两块纯注意力字节语言模型（$d = 128, H = 4, d_h = 32$，绑定输出头），在 WikiText-103 上于 $n = 128$ 处训练。

<!--en:206e2518-->
- **输入方案（`learned`、`sinusoidal`）**：在 `embed(X)` 内一次性加上位置向量。

<!--en:4bb9935a-->
- **注意力层方案（`rope`、`alibi`、`none`）**：保持嵌入不动，作用于每个块的 `attend` 调用中。

<!--en:f19504de-->
::: {.slide title="实现 embed 与 attend"}

<!--en:0b473ed6-->
[TinyCharLM 实现]{.kicker}

<!--en:285cd9c6-->
RoPE 在每个块内旋转 `q` 与 `k`；ALiBi 向得分加上偏置 `-m_h * (i - j)`：

<!--en:aebe575f-->
::: {.slide title="短训（128）与长测（至 512）"}

<!--en:4934aaaa-->
[外推基准]{.kicker}

<!--en:4e1116ab-->
在上下文 $n = 128$ 处为每种方案训练 $3$ 个种子共 $3{,}000$ 步 AdamW 后，在重组为 $n \in \{128, 256, 512\}$ 窗口的相同 WikiText-103 验证字节上评估验证字节困惑度：

<!--en:d504b150-->
::: {.slide title="分析域内对比域外困惑度"}

<!--en:de1bc839-->
[外推为何失效]{.kicker}

<!--en:f8f859e3-->
由于因果掩码保证无论总窗口多长，位置 $0 \ldots 127$ 的 logit 完全一致，因此 $n \in \{256, 512\}$ 处的全部困惑度上升都来自位置 $\ge 128$：

<!--en:0f2a51f8-->
- **RoPE 域内夺冠（$n = 128$ 处 $7.3$）但在 $512$ 处退化（$\approx 27$）**：纯偏移旋转在训练窗口内提供最强归纳偏置，但偏移 $> 127$ 时低频对转入训练未曾见过的角度扇区。

<!--en:041727e7-->
- **学得（$9.6 \to 20$～$25$）与正弦（$\approx 9.7 \to \approx 15.5$）**：学得嵌入踩中未训练的随机行 $128 \ldots 511$；正弦慢频列取到与内容–位置交叉项冲突的新组合。

<!--en:b7f585cf-->
- **NoPE 停滞在字节二元语法基线（$11.6$）**：缺少显式位置编码时，两块纯注意力模型几乎只依据残差流中的当前字节预测。

<!--en:7b6c3b50-->
::: {.slide title="陷阱：平坦困惑度等于利用长程上下文吗？"}

<!--en:866a7db4-->
[在窗口外探测 ALiBi]{.kicker}

<!--en:6ba9a296-->
ALiBi 的困惑度从 $n = 128$ 到 $n = 512$ 完全平坦地停在 $\approx 9.9$。ALiBi 究竟是从 $\ge 128$ 位置之前的字节提取了有用信息，还是干脆忽略了它们？

<!--en:2fe4c0bc-->
**诊断说明**：硬屏蔽所有距离 $\ge 128$ 的键（`WindowedALiBi`）后，ALiBi 在 $512$ 处的困惑度纹丝不动（$9.9$）。陡峭头（$1, 2$）在 $128$ 之外分配 $0.000$ 权重，缓和头（$3, 4$）仅做宽近因平均。平坦外推曲线表明方案在远距键上*不崩溃*，而非*检索*到了它们。

<!--en:b42514ca-->
::: {.slide title="RoPE 为何失效：快频对对比慢频对"}

<!--en:ef8b95ed-->
[频率分解]{.kicker}

<!--en:92dc3930-->
- **6 个快频对（$m = 0 \ldots 5$，周期 $\le 112 < 128$）**：在 $128$ 字节训练窗口内转完完整 $2\pi$ 圆周；偏移 $400$ 处的每个角度在模 $2\pi$ 意义下早已见过。

<!--en:e41f760c-->
- **10 个慢频对（$m = 6 \ldots 15$，周期 $199$ 至 $35{,}000 > 128$）**：在 $n = 512$ 处转入未见过角度区域，破坏 QK 点积。

<!--en:cdda6d8a-->
- **选择性慢频对缩放**：保持快频对缩放为 $1.0$（保留局部字节相位），仅将慢频对按 $128/512 = 0.25$ 缩放。

<!--en:821a05f7-->
::: {.slide title="通过缩放慢频对实现零样本上下文扩展"}

<!--en:880d147a-->
[选择性插值]{.kicker}

<!--en:4e52af0e-->
保持 $6$ 个快频对不动（`scale = 1.0`），*仅*将 $10$ 个慢频对乘以 $128/512 = 0.25$，**无需更新单个模型权重**即可将长度 $512$ 的困惑度从 $\approx 27$ 修复至 $\approx 9$：

<!--en:d280c1fc-->
不经微调而均匀缩放所有对（`all pairs`）会在所有上下文长度上毁掉局部字节分辨率（困惑度 $\sim 40\text{--}41$，劣于二元语法），而选择性慢频对缩放既保留局部相位，又仅压缩分布外慢频角度。

<!--en:62ac33bb-->
::: {.slide title="生产方案：YaRN 与 NTK 感知缩放"}

<!--en:5ab26556-->
[长上下文大语言模型工程]{.kicker}

<!--en:6fc3f2cc-->
现代开源权重语言模型采用两种密切相关的频率缩放技术，将 RoPE 上下文从 $4\text{K}$/$8\text{K}$ 扩展至 $128\text{K}+$：

<!--en:5704506c-->
- **NTK 感知基频缩放**：对上下文扩展因子 $s = L_{\textrm{new}} / L_{\textrm{train}}$，将 RoPE 基频 $b = 10000$ 替换为 $b' = b \cdot s^{d_h / (d_h - 2)}$。
  - 第 $m = 0$ 对保持频率 $\omega_0 = (b')^0 = 1$ 弧度/词元（保留局部分辨率）。
  - 最慢对 $m = (d_h - 2)/2$ 的频率除以 $(b'/b)^{(d_h-2)/d_h} = s$，将长 $s$ 倍的上下文塞回已训练角度弧内。

<!--en:6d49bda8-->
- **YaRN（Yet another RoPE extensioN，Peng 等，2024）**：保持快频不变（$\text{scale} = 1$），线性插值慢频（$\text{scale} = 1/s$），以平滑斜坡过渡中间频率，并施加 softmax 温度缩放，随后短暂微调。

<!--en:2c379d9a-->
::: {.slide title="概念自测：对称性、RoPE 与外推"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:fbc3c5d2-->
检验对位置编码与上下文扩展的掌握：

<!--en:b47fd322-->
1. **RoPE 中的相对夹角**：第 $m = 0$ 对按 $\omega_0 = 1\text{ rad/token}$ 旋转。若查询与键拥有相同的未旋转第 $0$ 对向量，当查询位于 $i = 3$、键位于 $j = 5$ 时，两者第 $0$ 对向量夹角是多少？若 $i = 1{,}003$、$j = 1{,}005$ 呢？

<!--en:0dc7c8f7-->
2. **加性交叉项**：在 $(\mathbf{x}_i + \mathbf{p}_i)^\top \mathbf{A}\,(\mathbf{x}_j + \mathbf{p}_j)$ 中，将两个词元同时平移 $+17$ 位（$i \mapsto i+17$，$j \mapsto j+17$）会改变哪些项？

<!--en:463de279-->
3. **NTK 感知基频计算**：用 NTK 感知缩放将宽度 $d_h = 64$、基频 $b = 10{,}000$ 的头从 $4\text{K}$ 扩展至 $16\text{K}$ 词元（$s = 4$），新基频 $b'$ 是多少？

<!--en:557b98b6-->
**答案**：

<!--en:2f75b359-->
1. **两种情况均为 $2\text{ radians}$**（$(5 - 3)\omega_0 = (1005 - 1003)\omega_0 = 2$）。只有相对偏移 $j - i$ 影响夹角与点积。

<!--en:464c366f-->
2. **内容–位置交叉项** $\mathbf{x}_i^\top\mathbf{A}\mathbf{p}_j$ 与 $\mathbf{p}_i^\top\mathbf{A}\mathbf{x}_j$（以及 $\mathbf{p}_i^\top\mathbf{A}\mathbf{p}_j$，除非 $\mathbf{A}$ 是 $2 \times 2$ 缩放旋转块对角矩阵）。

<!--en:88789151-->
3. **$b' = 10{,}000 \times 4^{64/62} \approx 41{,}826$**，保持 $\omega_0 = 1$ 不变，同时将最慢频率 $\omega_{31}$ 除以 $4$。

<!--en:963d3627-->
::: {.slide title="小结：注意力中的位置信息"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:037bce8a-->
| 方案 | 注入规则 | 相对偏移不变？| 域内困惑度（$128$） | 外推困惑度（$512$） | 主要优势与局限 |

<!--en:771888a7-->
| **NoPE** | 仅因果掩码 $j \le i$ | 不适用 | $\approx 11.7$ | $\approx 11.8$ | 零开销，但浅层模型位置分辨率弱 |

<!--en:037bbfdf-->
| **学得** | $\mathbf{x}_i + \mathbf{p}_i$（可训练表） | 否 | $9.6$ | $20$～$25$ | 域内简单灵活；行 $\ge L_{\textrm{train}}$ 零梯度 |

<!--en:aa6ceb2c-->
| **正弦** | $\mathbf{x}_i + \mathbf{p}_i/\sqrt{d}$（固定正弦） | 否（交叉项） | $\approx 9.7$ | $\approx 15.5$ | 无参数计数器；平移时加性交叉项破裂 |

<!--en:c5d3ea58-->
| **ALiBi** | $s_{ij} - m_h(i - j)$ | 是 | $\approx 10$ | **$9.9$** | 靠近因偏置平坦外推；衰减远距键 |

<!--en:e797bed4-->
| **RoPE** | $(\mathbf{R}_i\mathbf{q}_i)^\top(\mathbf{R}_j\mathbf{k}_j) = \mathbf{q}_i^\top\mathbf{R}_{j-i}\mathbf{k}_j$ | **是（精确）** | **$7.3$** | $\approx 27 \to \mathbf{\approx 9}^*$ | 域内质量最佳；$*$ 慢频对 / YaRN 缩放修复长上下文 |
