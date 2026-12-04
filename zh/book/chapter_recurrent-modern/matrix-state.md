<!--en:17f19eff-->
# 矩阵状态循环

<!--en:1408ca56-->
:numref:`sec_mamba` 中的选择性状态空间模型能够逐个词元地决定保留什么以及保留多久，但我们尚未探讨固定大小的状态究竟能存储和检索多少组不同的关联。语言建模的很大一部分依赖*联想回忆*——将键与值绑定（例如 `rate = 0.05`，或“Mira 是这艘船的工程师”），并在数百个词元之后键再次出现时检索出对应的值。Transformer 通过把过去所有的键与值保存在不断增长的 KV 缓存中、并将查询与它们逐一比对来解决联想回忆。固定大小的循环状态能否同样存储和检索键值对？其容量又如何随状态规模扩展？

<!--en:7f17cf58-->
答案是肯定的——只要将状态设为*矩阵* $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$，通过累加外积 $\mathbf{v}_t \mathbf{k}_t^\top$ 更新，并通过矩阵-向量乘法 $\mathbf{S}_t \mathbf{q}_t$ 查询。我们其实已经见过这种结构的两个实例：未归一化的线性注意力（:numref:`sec_windowed-linear-attention`）以及 Mamba 中 $H \times N$ 的通道-状态矩阵（:numref:`sec_mamba`）。下文我们将推导外积矩阵记忆的精确检索误差与容量缩放律，引入输入依赖的标量衰减以遗忘陈旧键值对，建立衰减矩阵循环与因果掩码线性注意力之间的*状态空间对偶*，实现硬件高效的分块训练算法（`chunked_linear_attention`），并检验训练好的 `GatedLinearAttention` 层在多查询联想回忆任务上是否遵循理论容量律。

<!--en:0c392e24-->
## 联想记忆

<!--en:73238bd4-->
### 写入与读取键值对

<!--en:54eae992-->
最简单的联想记忆通过对外积求和来存储键值对。以 $\mathbb{R}^2$ 中的玩具示例来说，将正交单位键 $\mathbf{k}_1 = (1, 0)^\top$ 与 $\mathbf{k}_2 = (0, 1)^\top$ 分别绑定到标量值 $v_1 = 3$ 与 $v_2 = 5$，存入行向量 $\mathbf{S} = v_1 \mathbf{k}_1^\top + v_2 \mathbf{k}_2^\top = (3, 5)$。用任一键右乘都能无误差地取回对应值：$\mathbf{S}\mathbf{k}_1 = 3$ 且 $\mathbf{S}\mathbf{k}_2 = 5$。然而，一旦加入第三对 $\mathbf{k}_3 = (1, 1)^\top / \sqrt{2}$ 与 $v_3 = 7$，$\mathbf{k}_3$ 便会与 $\mathbf{k}_1$ 和 $\mathbf{k}_2$ 重叠：$\mathbf{S}$ 变为 $(3 + 7/\sqrt{2}, 5 + 7/\sqrt{2}) \approx (7.95, 9.95)$，查询 $\mathbf{k}_1$ 返回 $7.95$ 而非 $3$。两个键维度至多容纳两个互不串扰的正交键。

<!--en:d9f524c8-->
一般地，给定键向量 $\mathbf{k}_t \in \mathbb{R}^{d_k}$、值向量 $\mathbf{v}_t \in \mathbb{R}^{d_v}$ 和查询向量 $\mathbf{q}_t \in \mathbb{R}^{d_k}$，状态为矩阵 $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$，每步按如下方式更新与读取：

<!--en:47fc06ed-->
每次写入都会叠加一个秩一矩阵 $\mathbf{v}_t \mathbf{k}_t^\top$，将方向 $\mathbf{k}_t$ 映射到 $\mathbf{v}_t$，其中 $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t)$ 是词元表示的可学习线性投影。

<!--en:c9c1690f-->
### 线性注意力

<!--en:22ff05d5-->
从 $\mathbf{S}_0 = \mathbf{0}$ 出发展开 :eqref:`eq_ms-recurrence`，可见加性矩阵循环计算的正是未归一化的因果线性注意力（:numref:`sec_windowed-linear-attention`，:citet:`Katharopoulos.Vyas.Pappas.ea.2020`）：

<!--en:6090a26e-->
从右侧求值时，每个输出 $\mathbf{y}_t$ 以点积相似度 $\mathbf{k}_s^\top \mathbf{q}_t$ 对所有过去的值 $\mathbf{v}_s$ 加权；从左侧求值时，外积之和则保存在固定大小的循环状态 $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ 中向后传递。

<!--en:08d441d6-->
### 干扰

<!--en:bec15793-->
在串扰淹没信号之前，$\mathbf{S} = \sum_{i=1}^n \mathbf{v}_i \mathbf{k}_i^\top$ 究竟能存储多少对键值？用已存单位键 $\mathbf{k}_j$（$\|\mathbf{k}_j\| = 1$）查询时，目标值与其余 $n - 1$ 对带来的干扰分离如下：

<!--en:59a81a77-->
精确零误差读出要求键两两正交，而 $\mathbb{R}^{d_k}$ 中至多存在 $d_k$ 个正交键。对于随机单位键，我们可以精确计算出期望干扰。

<!--en:85b1d5a3-->
**命题**。设 $\mathbf{k}_1, \ldots, \mathbf{k}_n$ 独立且均匀分布在 $\mathbb{R}^{d_k}$ 的单位球面上，并设 $\mathbf{v}_1, \ldots, \mathbf{v}_n \in \mathbb{R}^{d_v}$ 为独立于键选取的单位向量。则每个已存键处的期望平方检索误差为：

<!--en:e5f1234f-->
**证明**。展开 $\sum_{i \neq j} (\mathbf{k}_i^\top \mathbf{k}_j)\mathbf{v}_i$ 的平方范数，由于在给定 $\mathbf{k}_j$ 的条件下，$\mathbf{k}_i^\top \mathbf{k}_j$ 与 $\mathbf{k}_l^\top \mathbf{k}_j$（$i \neq l$）相互独立且均值为零，所有交叉项的期望均为零。又因 $\|\mathbf{v}_i\|^2 = 1$，仅余 $n - 1$ 个对角项 $\mathbb{E}[(\mathbf{k}_i^\top \mathbf{k}_j)^2]$。由 $\mathbb{R}^{d_k}$ 单位球面的旋转对称性，$\mathbf{k}_i$ 的每个坐标的期望平方均为 $1/d_k$，因此 $\mathbb{E}[(\mathbf{k}_i^\top \mathbf{k}_j)^2] = 1/d_k$。对这 $n - 1$ 个干扰项求和即得 $(n - 1)/d_k$。$\blacksquare$

<!--en:fde9db7b-->
注意检索误差仅取决于负载比 $(n - 1)/d_k$，而与键值对*何时*写入无关：加性记忆丢失信息是因为拥挤，而非衰老。

<!--en:696b0e5a-->
为了在 NumPy 中实证检验 :eqref:`eq_ms-capacity-law`，`matrix_memory` 将 $n$ 对单位键与码本值写入 $\mathbf{S} = \sum_{i=1}^n \mathbf{v}_i \mathbf{k}_i^\top$（可选共享方向相关性 $\rho$），并返回均方检索误差以及在 256 向量单位码本上的最近邻召回率：

<!--en:65fd7061-->
我们在负载 $n \in \{8, 16, \ldots, 512\}$ 上评估独立随机键（$d_k \in \{32, 64, 128\}, \rho = 0$）与相关键（$d_k = 64, \rho = 0.5$）下的 `matrix_memory`，并将平方读取误差与理论直线 $(n - 1)/d_k$ 绘制在同一图中：

<!--en:c49f4300-->
图像和表格凸显出两条规律：

<!--en:21174fba-->
1. **召回率随状态总元素数 $d_k d_v$ 缩放**：平方误差曲线完全贴合 $(n - 1)/d_k$。然而在 $n = d_k = d_v = 64$ 处，尽管总平方误差已达 $\approx 1$（与单位信号 $\|\mathbf{v}_j\|^2 = 1$ 相当），最近邻召回率仍高达 $1.00$（在 $n = 128$ 时仍为 $96\%$）。原因在于干扰向量在全部 $d_v$ 个值维度上各向同性地分散，因此它投影到任意单个候选码本向量上的方差仅为 $\approx n / (d_k d_v)$。当 $d_v = d_k$ 时，将 $d_k$ 翻倍会使状态元素数 $d_k d_v$ 增至四倍，固定准确率下可召回的键值对数也随之增至四倍（$d_k = 32$ 时的 $n = 32$ 与 $d_k = 64$ 时的 $n = 128$ 均达 $96\%$，$d_k = 128$ 时 $n = 512$ 达 $94\%$；练习 :exref:`ex_ms-value-width` 将分别改变 $d_k$ 与 $d_v$）。

<!--en:af16c627-->
2. **键相关性导致不可约误差下界**：当键以权重 $\rho$ 共享同一方向时，成对键重叠的平均值为 $\approx \rho^2$，对零均值的值而言期望平方误差为：

   $$
   \mathbb{E}\,\big\|\mathbf{S}\mathbf{k}_j - \mathbf{v}_j\big\|^2 \approx
   (n - 1)\Big(\rho^4 + \frac{(1 - \rho^2)^2}{d_k}\Big)
   $$

   （外加来自有限码本样本均值的 $n$ 二次项；参见练习 :exref:`ex_ms-correlated-keys`）。由于 $\rho^4$ 不会随 $d_k$ 增大而缩小，相关键（$\rho = 0.5$）使 $n = d_k = 64$ 时的召回率从 $1.00$ 骤降至 $0.49$。

<!--en:f74a1750-->
## 衰减

<!--en:707cfc85-->
### 遗忘旧键值对

<!--en:fa3dd979-->
若没有衰减，曾经写入的每一对键值都会以全权重留在 $\mathbf{S}_t$ 中，干扰便随序列长度无界增长。在每次写入前用标量衰减 $a_t \in (0, 1)$ 乘以状态，即可让较早的键值对逐渐淡出：

<!--en:8c2f15ff-->
在常数衰减 $a$ 下，$\ell$ 步前写入的键值对携带权重 $a^\ell$。权重之和为 $1/(1 - a)$（相当于 $1/(1 - a)$ 对的有效窗口），而进入干扰方差的权重平方和为 $1/(1 - a^2)$，从而无论总序列多长，稳态期望干扰均以 $1 / ((1 - a^2) d_k)$ 为上界（练习 :exref:`ex_ms-sliding-window`）。根据输入词元计算 $a_t$，可让每个头在一段跨度内保持状态并在主题或从句边界处清空它。（相关变体包括 RetNet :cite:`Sun.Dong.Huang.ea.2023` 中的逐头固定衰减、Mamba-2 :cite:`Dao.Gu.2024` 中的逐头输入依赖标量衰减，以及门控线性注意力 :cite:`Yang.Wang.Shen.ea.2024` 中的逐键坐标向量衰减 $\mathbf{S}_{t-1}\textrm{diag}(\boldsymbol{\alpha}_t)$；此处我们为每个头使用单个输入依赖标量衰减。）

<!--en:f49f0942-->
### 将选择性状态空间模型视为矩阵记忆

<!--en:524ea3a2-->
将 Mamba 选择性 SSM（:numref:`sec_mamba`，略去跳跃连接 $D_c x_{t,c}$）的 $H$ 个通道状态 $\mathbf{h}_t^{(c)} \in \mathbb{R}^N$ 按行堆叠为矩阵 $\mathbf{S}_t \in \mathbb{R}^{H \times N}$，可见 Mamba 本身就是一种衰减矩阵状态循环：

<!--en:1f0370bd-->
与 :eqref:`eq_ms-decay` 逐项对照，值向量为 $\mathbf{v}_t = \boldsymbol{\Delta}_t \odot \mathbf{x}_t \in \mathbb{R}^H$，键向量为 $\mathbf{k}_t = \mathbf{B}_t \in \mathbb{R}^N$，查询向量为 $\mathbf{q}_t = \mathbf{C}_t \in \mathbb{R}^N$。唯一区别在于 Mamba 的衰减矩阵 $\mathbf{E}_t \in \mathbb{R}^{H \times N}$ 在通道与状态两个维度上都变化；将 $\mathbf{E}_t$ 限制为每个头单个标量 $a_t$ 即得 Mamba-2 :cite:`Dao.Gu.2024`（练习 :exref:`ex_ms-mamba`），并开启下文的矩阵乘法对偶形式。

<!--en:1d563f52-->
## 对偶形式

<!--en:7bab332e-->
### 带衰减的展开

<!--en:e662ade6-->
从 $\mathbf{S}_0 = \mathbf{0}$ 出发展开 :eqref:`eq_ms-decay`，可知第 $s$ 步写入的键值对到达第 $t \ge s$ 步时会被累积衰减乘积 $L_{ts} = a_{s+1} a_{s+2} \cdots a_t$ 衰减：

<!--en:aebf667d-->
将 $\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t, \mathbf{y}_t$ 按行堆叠为 $\mathbf{Q}, \mathbf{K}, \mathbf{V}, \mathbf{Y}$，并在 $s > t$ 时令 $L_{ts} = 0$，即得*对偶形式*：

<!--en:5922a188-->
:eqref:`eq_ms-semiseparable` 正是带有*可学习、输入依赖衰减掩码* $\mathbf{L}$ 的因果线性注意力——:citet:`Dao.Gu.2024` 将这一对应关系称为*状态空间对偶*（SSD）。以逐步循环求值 :eqref:`eq_ms-semiseparable` 需要 $O(T d_v d_k)$ 计算量与 $O(d_v d_k)$ 显存；通过完整的 $T \times T$ 矩阵 $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$ 求值则可运行并行矩阵乘法，耗费 $O(T^2(d_k + d_v))$ 计算量与 $O(T^2)$ 显存。下面我们显式写出这两种形式，先从顺序逐步循环 `linear_attention_recurrent` 开始：

<!--en:be53f146-->
接着，`decay_mask(log_a)` 通过前缀和构造下三角衰减矩阵 $L_{ts} = \exp(\sum_{r=s+1}^t \log a_r)$，使 `linear_attention_dual` 能够一次性在所有位置上计算 $\mathbf{Y} = (\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top)\mathbf{V}$：

<!--en:5dbd7fcc-->
### 分块计算

<!--en:d5b3a7c5-->
两种纯粹形式都不适合 GPU 训练：词元级循环需要执行 $T$ 个微小顺序步骤，而完整对偶形式要为每个头物化 $T \times T$ 矩阵。*分块*将序列划分为 $T / m$ 个长度为 $m$ 的块，兼得两者之长（:numref:`fig_ms-semiseparable`）。由于任意跨块衰减 $L_{ts}$ 都可分解为（键到所在块末的衰减）$\times$（中间整块衰减）$\times$（查询自所在块首的衰减），$\mathbf{L}$ 的每个非对角块秩为 $1$——而 $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$ 的每个非对角块秩至多为 $d_k$，可由跨块边界传递的 $d_v \times d_k$ 状态矩阵完全概括（练习 :exref:`ex_ms-rank-one`）。

<!--en:3d0629df-->
![随机衰减下 :eqref:`eq_ms-semiseparable` 的掩码 $\mathbf{L}$ 分块示意图。对角块（蓝框）是并行计算的小型掩码注意力乘积。对角线以下的每个块（橙框）在 $\mathbf{L}$ 中秩为一、在 $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$ 中秩至多为 $d_k$，由块间传递的状态（箭头）完全刻画；随衰减累乘，阴影逐渐变淡。](../img/mdl-modernrnn-semiseparable.svg)

<!--en:676da4f0-->
将每个块内的位置从 $1$ 编号至 $m$，`chunked_linear_attention` 分三步批量执行：

<!--en:3047b8ac-->
1. **块内计算（对角块）**：在每个长度为 $m$ 的块内，利用其 $m \times m$ 衰减掩码并行求值对偶形式（:eqref:`eq_ms-semiseparable`）。

<!--en:924f9621-->
2. **块间传递（块边界状态）**：设 $\gamma^{(c)} = a_1 \cdots a_m$ 为第 $c$ 块的总衰减。第 $c$ 块末尾的状态满足块级线性循环

   $$\mathbf{S}^{(c)} = \gamma^{(c)}\, \mathbf{S}^{(c-1)} + \sum_{t=1}^{m}
   L_{mt}\, \mathbf{v}_t \mathbf{k}_t^\top,$$

   可由 `d2l.linear_scan` 在 $\lceil \log_2(T/m) \rceil$ 轮内跨全部 $T / m$ 个块求得。

<!--en:1260dfe1-->
3. **历史状态读出（非对角块）**：向第 $c$ 块的每个位置 $t$ 加上 $(a_1 \cdots a_t)\,\mathbf{S}^{(c-1)}\mathbf{q}_t$。

<!--en:f7c00f01-->
此时几乎全部浮点运算都转化为稠密矩阵乘法，峰值工作显存也从 $O(T^2)$ 降至 $O(Tm + (T/m) d_v d_k)$。

<!--en:be75fd21-->
我们来验证在长度为 $T = 512$ 的序列上，顺序循环、完整对偶形式以及块大小 $m \in \{16, 64, 256\}$ 的分块算法在 float32 精度下完全一致。

<!--en:969fb426-->
所有形式的相对误差均吻合至 $\sim 10^{-6}$（练习 :exref:`ex_ms-operations` 分析了最优块大小 $m$）。

<!--en:03ba5c53-->
## 门控线性注意力层

<!--en:2cdc020d-->
### 网络层设计

<!--en:43fb5364-->
`GatedLinearAttention` 将多头分块线性注意力封装为序列混合器。对于每个头 $h$，它计算输入依赖的标量衰减 $a_{t,h} = \sigma(\mathbf{w}_h^\top \mathbf{x}_t + b_h)$，并通过 `init_decays` 初始化偏置，使初始时间尺度 $\tau_h$（$a_{t,h} \approx e^{-1/\tau_h}$）在各头间对数均匀覆盖 $[4, 256]$ 步。

<!--en:500c3b18-->
我们将记忆更新封装在独立的 `memory` 方法中，以便 :numref:`sec_deltanet` 继承 `GatedLinearAttention` 并替换为 Delta 法则而无需重复实现模块其余部分。`heads_to_batch` 与 `batch_to_heads` 负责将头轴折叠进批次轴或展开还原。

<!--en:1743c351-->
在前向传播中（:numref:`fig_ms-gla-layer`）：

<!--en:6024ab52-->
1. 宽度为 4 的深度因果卷积与 SiLU 将相邻词元混合进 $(\mathbf{Q}, \mathbf{K}, \mathbf{V})$，使位置 $t$ 的值词元能在单层内直接与位置 $t - 1$ 的键词元绑定（:numref:`sec_hybrids` 将对该卷积做消融）。

<!--en:906fcbd5-->
2. 对查询与键执行 $\ell_2$ 归一化使其成为单位向量（与 :eqref:`eq_ms-capacity-law` 的设定一致）。

<!--en:69cd6401-->
3. 对每个头的读出做 RMS 规范化，经 $\textrm{SiLU}(\mathbf{W}_g \mathbf{x}_t)$ 门控后投影回宽度 $d$ :cite:`Yang.Wang.Shen.ea.2024`。

<!--en:a2fecba2-->
![门控线性注意力层。一次投影与短因果卷积产生所有头的查询、键与值，第二次投影给出每个头的衰减 $a_t$。矩阵记忆以分块方式计算，其读出逐头进行 RMS 规范化，与由输入算出的门相乘后投影回宽度 $d$。](../img/mdl-modernrnn-gla-layer.svg)

<!--en:a9dfdd80-->
### 联想回忆

<!--en:3520e417-->
训练好的神经网络是否按照随机键推导出的 $O(d_k d_v)$ 容量律来填充其矩阵状态？我们使用合成的*多查询联想回忆*基准 :cite:`Arora.Eyuboglu.Timalsina.ea.2024` 对此进行检验。每条序列先呈现 $n$ 个键值对（一个互异键词元后接一个取自 4 个类别的值词元），再接可选填充词元，最后以随机顺序再次给出全部 $n$ 个键作为查询。（选项 `num_rebound` 与 `gap` 会用新值覆盖部分键，将在 :numref:`sec_deltanet` 中使用。）

<!--en:2313cf0b-->
我们先查看一条包含 4 对键值与 1 个重绑定键的短序列（词元 `0..3` 为值，`4..515` 为键，`516` 为填充）：

<!--en:1110dfe7-->
我们保存训练框架 `train_recall`：它使用 AdamW（带余弦预热，峰值学习率 $0.01$）训练 2,000 步，循环遍历键值对负载 $n \in \{4, 8, 16, 32, 64\}$，并在 1,024 条新序列上评估每个负载下的召回率。

<!--en:d6b11775-->
为了在*不改变*模型宽度或参数量的前提下调节矩阵状态容量，我们在 `memory_model(num_heads)` 中固定宽度为 $d = 32$ 的两块 `SeqLM`，将其划分为 $h \in \{8, 4, 2\}$ 个维度为 $e = d / h \in \{4, 8, 16\}$ 的头：

<!--en:385f4e66-->
由于每个头维护一个 $e \times e$ 状态矩阵，每层状态总元素数按 $h \cdot e^2 = d \cdot e \in \{128, 256, 512\}$ 缩放，而总参数量几乎完全相同（约 $37{,}000$）。我们使用 `train_recall` 对每种头配置各训练两次：

<!--en:83e54df0-->
绘制并列表展示平均召回准确率随键值对数量 $n \in \{4, 8, 16, 32, 64\}$ 的变化，即可看出检索容量如何随状态总元素数扩展：

<!--en:18be78bc-->
三种配置在 4 对键值上均能完美解决（$\ge 98\%$）；随着负载增加，召回率直接随状态元素数缩放：将状态容量从 128 个元素（$8 \times 4^2$）翻倍至 256 个元素（$4 \times 8^2$），在固定准确率下可召回的键值对数大致翻倍（64 对处从 $\sim 0.50$ 升至 $\sim 0.75$），而 512 个元素（$2 \times 16^2$）在所有 $\ge 16$ 的负载上均优于 128 个元素。

<!--en:25d350da-->
所有加性矩阵记忆仍存在一个结构缺陷：写入 $\mathbf{v}_t \mathbf{k}_t^\top$ 只是简单地*叠加*到 $\mathbf{k}_t$ 下已存的值上。如果某个键第二次被绑定到新值，查询该键将返回新旧值的叠加。教会记忆*覆盖*键的旧值正是 :numref:`sec_deltanet` 的主题。

<!--en:30ac03ff-->
## 小结

<!--en:a435fbad-->
矩阵值状态 $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ 通过外积写入 $\mathbf{v}_t \mathbf{k}_t^\top$ 存储键值对，并通过线性查询 $\mathbf{S}_t \mathbf{q}_t$ 检索。展开后，该循环正是因果线性注意力——而 Mamba 的选择性 SSM 则是键为 $\mathbf{B}_t$、查询为 $\mathbf{C}_t$ 的一个特例。在随机单位键下，成对串扰在 $n$ 次写入后产生 $(n - 1)/d_k$ 的期望平方检索误差，而最近邻召回容量随状态总元素数 $d_k d_v$ 缩放。为每个头加入输入依赖的标量衰减 $a_t \in (0, 1)$ 可使旧键值对淡出，并导出与因果掩码线性注意力 $\mathbf{Y} = (\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top)\mathbf{V}$ 之间的*状态空间对偶*。以分块方式求值该对偶形式，在 $O(T)$ 显存下结合了块内并行矩阵乘法与块间扫描。在固定参数量的多查询联想回忆任务上，将 `GatedLinearAttention` 层的状态元素数翻倍大致使可召回键值对数翻倍，但纯加性写入仍无法覆盖先前已绑定的键。

<!--en:2294243a-->
## 练习

<!--en:17cf6afe-->
1. **将 Mamba 视为矩阵记忆**。 在 $\mathbf{S}_t = \mathbf{E}_t \odot \mathbf{S}_{t-1} + (\boldsymbol{\Delta}_t \odot \mathbf{x}_t)\, \mathbf{B}_t^\top$（其中 $\mathbf{E}_t = \exp(\textrm{diag}(\boldsymbol{\Delta}_t)\, \boldsymbol{\Lambda})$）这一形式中，衰减的对数是将速率矩阵第 $c$ 行乘以步长 $\Delta_{t,c}$ 所得。
    1. 对 $\boldsymbol{\Delta}_t$ 和速率 $\boldsymbol{\Lambda}$ 施加哪些条件，可使 $\mathbf{E}_t$ 成为全一矩阵的标量倍，从而使更新具有 :eqref:`eq_ms-decay` 的形式？Mamba-2 施加了其中哪些条件，又保留了哪些输入依赖项？
    1. 针对本节中的每种衰减形式（RetNet、Mamba-2、门控线性注意力、Mamba），统计每个词元决定单个 $d_v \times d_k$ 头的衰减所需的输入依赖数值个数。
   :exlabel:`ex_ms-mamba`

<!--en:00d905e4-->
1. **秩一分块**。 设 $p_t = a_1 a_2 \cdots a_t$ 为 :eqref:`eq_ms-semiseparable` 中衰减的连乘积。
    1. 用 $p_t$ 表示 $L_{ts}$，并证明 $\mathbf{L}$ 中凡是所有行索引均不小于列索引的子矩阵，其秩均为一。
    1. 推导出 $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$ 中将某一块耦合到更早块的每个子块秩至多为 $d_k$。指出 `chunked_linear_attention` 在何处分别施加该子块的查询侧衰减与键侧衰减。
    1. 若采用逐键坐标衰减 $\mathbf{S}_t = \mathbf{S}_{t-1} \textrm{diag}(\boldsymbol{\alpha}_t) + \mathbf{v}_t \mathbf{k}_t^\top$，则不存在单个掩码 $\mathbf{L}$ 乘以 $\mathbf{Q}\mathbf{K}^\top$。写出查询 $t$ 与键 $s$ 的衰减分数，并证明耦合两块的子块秩仍至多为 $d_k$。
   :exlabel:`ex_ms-rank-one`

<!--en:1b22bd61-->
1. **运算量统计**。 将一次乘加计为两次浮点运算，设 $d_k = d_v = d$，仅保留主导项。
    1. 统计长度为 $T$、块大小为 $m$ 时循环形式、对偶形式与分块形式的运算量，并将分块运算量拆分为算法的三个部分。
    1. 证明当 $m \le d$ 时，分块形式的运算量至多为循环形式的一个小常数倍；计算在 $T = 4096$、$d = 64$、$m = 256$ 时分块与对偶运算量之比。
    1. 将某种调度的运行时间建模为其运算量除以吞吐量 $P$，再加上每个顺序步骤的固定开销 $\tau$：循环形式有 $T$ 步，分块形式有 $T/m$ 步。求最小化分块时间的块大小，并在 $T = 4096$、$d = 64$、$P = 10^{13}$ 次运算/秒、$\tau = 5\,\mu\textrm{s}$ 下求值。该模型预测分块形式比循环形式快多少倍？
   :exlabel:`ex_ms-operations`

<!--en:5f715f8d-->
1. **相关键**。 ● `matrix_memory` 中 $\rho > 0$ 的键由 $\sqrt{1-\rho^2}\, \mathbf{g}_i + \rho\, \mathbf{c}$ 归一化得到，其中 $\mathbf{g}_i$ 为独立随机单位向量，$\mathbf{c}$ 为共享单位向量。正文公式将两不同键的重叠建模为 $\rho^2 + \epsilon_{ij}$（$\epsilon_{ij}$ 独立，均值为零、方差为 $(1-\rho^2)^2/d_k$），并假设值的均值为零。
    1. `matrix_memory` 的值取自 256 个随机向量组成的码本，其均值 $\bar{\mathbf{v}}$ 并不严格为零。证明这会给期望平方误差增加一项正比于 $(n-1)(n-2)\, \|\bar{\mathbf{v}}\|^2$ 的项，并将你的完整预测与实测误差比较。
    1. 将码本中心化（减去均值后再将每个条目重新归一化），验证曲线的上翘现象消失。
    1. 在 $d_k = 64$ 与 $d_k = 256$ 下测量 $\rho \in \{0, 0.25, 0.5, 0.75\}$ 的误差与召回率。对哪些 $\rho$ 增大键宽仍有帮助？误差在何处趋近 $(n-1) \rho^4$？
   :exlabel:`ex_ms-correlated-keys`

<!--en:711ec0c7-->
1. [code] **不同宽度的键与值**。 ● 为 `matrix_memory` 增加独立的值宽度参数 `d_v`，使码本包含 $\mathbb{R}^{d_v}$ 中的 256 个随机单位向量。
    1. 保持 $n/(d_k d_v) = 1/32$，测量 $(d_k, d_v) = (64, 64)$、$(256, 16)$ 与 $(16, 256)$ 的召回率。召回率是否仅取决于乘积 $d_k d_v$？
    1. 证明期望平方读取误差不依赖于 $d_v$，因此无法解释你测得的现象。
    1. 每个码本条目大约存储在 $n/256$ 个键下。证明它们与读取键的重叠沿该条目贡献了约 $n/(256\, d_k)$ 的方差分量，并用它解释乘积律在哪些形状下失效。
   :exlabel:`ex_ms-value-width`

<!--en:2c2e8660-->
1. [code] **作为滑动窗口的衰减**。 ● 为 `matrix_memory` 加入常数衰减 $a$，使在末尾前 $\ell$ 步写入的键值对以权重 $a^\ell$ 进入最终记忆。
    1. 在 $d_k = 64$ 且 $n = 256$ 下，针对 $a \in \{1, 0.99, 0.95, 0.9\}$ 分别测量最早四分之一与最新四分之一键值对的召回率。衰减给最新键值对带来了什么收益，又给最旧键值对造成了什么代价？
    1. 仿照命题的证明，证明任意键处的期望平方干扰至多为 $1 / ((1-a^2)\, d_k)$。证明无论 $a < 1$ 取何值，平方信号 $a^{2\ell}$ 超过该上界的键值对数目至多约为 $d_k / e$。
   :exlabel:`ex_ms-sliding-window`

<!--en:8afd5e9c-->
[讨论](https://d2l.discourse.group/t/36783)

<!--en:4bc4427d-->
矩阵状态循环与门控线性注意力<br>**外积键值记忆 · 容量与干扰律 · 状态空间对偶 · 分块训练**

<!--en:6488f651-->
::: {.slide title="从向量状态到联想键值矩阵"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:02923d0a-->
- **联想回忆**：自然语言与代码不断将键与值绑定（`rate = 0.05`），并在数百词元后取回。

<!--en:bc56dae6-->
- **外积矩阵状态**：将 $\mathbf{h}_t \in \mathbb{R}^d$ 升级为 $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$，按键寻址写入秩-1 外积并通过 $\mathbf{S}_t \mathbf{q}_t$ 查询。

<!--en:11907a2c-->
::: {.slide title="二维玩具示例中的外积写入与串扰"}

<!--en:9914b045-->
[几何直觉]{.kicker}

<!--en:fd786e2a-->
- **至多 $d_k$ 个正交键可精确读出**：在 $\mathbb{R}^2$ 中，正交键 $\mathbf{k}_1 = (1, 0)^\top, \mathbf{k}_2 = (0, 1)^\top$ 之间零干扰（$\mathbf{k}_1^\top \mathbf{k}_2 = 0$）。

<!--en:2808fd64-->
- **一旦 $n > d_k$ 即出现串扰**：加入第三个键 $\mathbf{k}_3 = (1, 1)^\top / \sqrt{2}$ 与 $v_3 = 7$ 会将 $7/\sqrt{2}$ 泄漏进 $\mathbf{S}\mathbf{k}_1 \approx 7.95$。

<!--en:388564bc-->
::: {.slide title="矩阵循环即未归一化线性注意力"}

<!--en:6c58586f-->
[左结合与右结合]{.kicker}

<!--en:351162c9-->
- **左结合（循环）**：在 $O(d_v d_k)$ 状态与每解码词元 $O(d_v d_k)$ 计算量下累积 $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$。

<!--en:208b5b2c-->
- **右结合（注意力）**：借助并行 Tensor Core GEMM 在分块内计算点积 $\mathbf{k}_s^\top \mathbf{q}_t$。

<!--en:8eec64e8-->
::: {.slide title="随机单位键的精确检索误差律"}

<!--en:58524fa2-->
[信号与干扰]{.kicker}

<!--en:10085186-->
- **拥挤而非衰老**：对于 $\mathbb{R}^{d_k}$ 球面上的随机单位键，每对已存键值的期望平方误差均为 $(n - 1)/d_k$。

<!--en:e0bc942f-->
- **一维码本投影**：沿任意错误码本向量 $\mathbf{c} \in \mathbb{R}^{d_v}$ 的投影方差降至 $(n - 1)/(d_k d_v)$。

<!--en:41026ef0-->
::: {.slide title="实测误差与码本召回率随键值对负载 n 的变化"}

<!--en:fe59451a-->
[理论容量与实测容量]{.kicker}

<!--en:da1bc446-->
实测平方误差与最近邻召回率（256 向量码本）同理论直线 $(n - 1)/d_k$ 的对比：

<!--en:65db5244-->
::: {.slide title="为何最近邻召回率随元素数 dk dv 缩放"}

<!--en:7d5a514d-->
[各向同性误差投影]{.kicker}

<!--en:fd43d6bc-->
观察表中 $d_k = d_v = 64$ 一行：在 $n = 64$ 对处，平方误差为 $(64-1)/64 \approx 1.0$（与单位信号 $\|\mathbf{v}_j\|^2 = 1$ 相当），但最近邻召回率仍达 **$1.00$**（$n = 128$ 时为 $0.96$）。为什么？

<!--en:1684dd86-->
- **在 $d_v$ 个值维度上各向同性分散**：总干扰向量的平方范数为 $\approx n / d_k$，但指向 $\mathbb{R}^{d_v}$ 中的随机方向。

<!--en:78032b1c-->
- **向任意错误码本向量 $\mathbf{c} \in \mathbb{R}^{d_v}$ 的一维投影**：只有沿 $\mathbf{c}$ 的分量会与真实值 $\mathbf{v}_j$ 竞争，而该一维投影的方差为：
  $$\textrm{Var}\big(\mathbf{c}^\top (\mathbf{S}\mathbf{k}_j - \mathbf{v}_j)\big) = \frac{n - 1}{d_k\, d_v}$$

<!--en:9fdd3f65-->
- **$O(d_k d_v)$ 元素数定律**：当 $d_v = d_k$ 时，将 $d_k$ 翻倍会使状态元素数 $d_k^2$ **增至四倍**，在 $\sim 95\%$ 准确率下可召回的键值对数也**增至四倍**（$32 \to 128 \to 512$ 对）。

<!--en:c451bfd7-->
::: {.slide title="陷阱：键相关性导致不可约误差下界"}

<!--en:5ea86018-->
[各向异性干扰]{.kicker}

<!--en:514aa53b-->
- **永不消失的重叠下界**：当键以权重 $\rho > 0$ 共享公共方向 $\mathbf{c}$ 时，下界 $(n - 1)\rho^4$ 不会随 $d_k \to \infty$ 缩小。

<!--en:6b04a845-->
- **实测崩塌**：在 $d_k = 64, \rho = 0.5$ 时，64 对召回率从 $1.00$ 跌至 $0.49$。

<!--en:1bf73291-->
::: {.slide title="借由输入依赖衰减实现有界干扰记忆"}

<!--en:3fc613cb-->
[遗忘陈旧键值对]{.kicker}

<!--en:aa7c9867-->
- **有效滑动窗口**：在常数衰减 $a$ 下，$\ell$ 步前写入的键值对权重为 $a^\ell$，总和为 $\frac{1}{1 - a}$（$a = 0.9$ 时 $10$ 对；$a = 0.99$ 时 $100$ 对）。

<!--en:88fafa97-->
- **有界稳态干扰**：权重平方和为 $\frac{1}{1 - a^2}$，使任意长度 $T$ 下的期望平方干扰均以 $\frac{1}{(1 - a^2)d_k}$ 为上界。

<!--en:2259d6f9-->
::: {.slide title="将 Mamba 与 Mamba-2 视为衰减矩阵状态循环"}

<!--en:aed72d15-->
[统一 SSM 与线性注意力]{.kicker}

<!--en:b2b5f05e-->
将 Mamba 选择性 SSM（§{sec_mamba}）的 $H$ 个通道状态 $\mathbf{h}_t^{(c)} \in \mathbb{R}^N$ 按行堆叠为矩阵 $\mathbf{S}_t \in \mathbb{R}^{H \times N}$，即可看出完全相同的外积记忆结构：

<!--en:aa44cf48-->
| 架构 | 值 $\mathbf{v}_t$ | 键 $\mathbf{k}_t$ 与查询 $\mathbf{q}_t$ | 作用于 $\mathbf{S}_{t-1} \in \mathbb{R}^{d_v \times d_k}$ 的衰减结构 |

<!--en:f15cde86-->
| **线性注意力** | $\mathbf{v}_t \in \mathbb{R}^{d_v}$ | $\mathbf{k}_t, \mathbf{q}_t \in \mathbb{R}^{d_k}$ | 无衰减（$a_t = 1$） |

<!--en:01458323-->
| **RetNet** | $\mathbf{v}_t \in \mathbb{R}^{d_v}$ | $\mathbf{k}_t, \mathbf{q}_t \in \mathbb{R}^{d_k}$ | 每头固定标量 $a \in (0, 1)$ |

<!--en:086dc0b2-->
| **Mamba-2 / 标量 GLA** | $\mathbf{v}_t \in \mathbb{R}^{d_v}$ | $\mathbf{k}_t, \mathbf{q}_t \in \mathbb{R}^{d_k}$ | 每头输入依赖标量 $a_t \in (0, 1)$ |

<!--en:9588f14f-->
| **向量衰减 GLA** | $\mathbf{v}_t \in \mathbb{R}^{d_v}$ | $\mathbf{k}_t, \mathbf{q}_t \in \mathbb{R}^{d_k}$ | 逐键坐标衰减 $\mathbf{S}_{t-1}\textrm{diag}(\boldsymbol{\alpha}_t)$（$\boldsymbol{\alpha}_t \in (0, 1)^{d_k}$） |

<!--en:2e9a9697-->
| **Mamba-1（§{sec_mamba}）** | $\boldsymbol{\Delta}_t \odot \mathbf{x}_t \in \mathbb{R}^H$ | $\mathbf{B}_t, \mathbf{C}_t \in \mathbb{R}^N$ | 完整按元素矩阵 $\mathbf{E}_t = \exp(\textrm{diag}(\boldsymbol{\Delta}_t)\boldsymbol{\Lambda})$ |

<!--en:4ebdb208-->
::: {.slide title="状态空间对偶（SSD）：循环形式与掩码对偶"}

<!--en:37aa3886-->
[原形式与对偶形式]{.kicker}

<!--en:7a0e571c-->
- **状态空间对偶（Dao 与 Gu，2024）**：$O(T d_v d_k)$ 的原始循环 $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$ 与 $O(T^2 d)$ 的因果掩码线性注意力对偶在 $L_{ts} = \prod_{r=s+1}^t a_r$ 时计算出完全相同的输出 $\mathbf{Y}$。

<!--en:5d9bdb44-->
::: {.slide title="分块半可分结构与分块训练"}

<!--en:a1391d3c-->
[硬件高效分块]{.kicker}

<!--en:3e604d70-->
将 $T$ 个词元划分为 $T/m$ 个长度为 $m$ 的块，兼顾 Tensor Core GEMM 吞吐与线性复杂度：

<!--en:13cebff9-->
1. **块内计算（蓝色对角 $m \times m$ 块）**：借助批量矩阵乘法在所有块上并行计算 $(\mathbf{L}_{\text{diag}} \odot \mathbf{Q}_c \mathbf{K}_c^\top)\mathbf{V}_c$。

<!--en:ca65f455-->
2. **块间扫描（橙色非对角块）**：由于 $L_{ts}$ 可跨块边界分解，$\mathbf{L}$ 的每个非对角块均具有**秩 $1$**（在 $\mathbf{L}\odot\mathbf{Q}\mathbf{K}^\top$ 中秩 $\le d_k$）。在 $T/m$ 个块上扫描 $d_v \times d_k$ 的块末状态 $\mathbf{S}^{(c)} = \gamma^{(c)}\mathbf{S}^{(c-1)} + \text{writes}^{(c)}$ 只需 $\lceil\log_2(T/m)\rceil$ 轮。

<!--en:5e3e535d-->
3. **历史状态读出**：向块内各位置加上 $(a_1\cdots a_t)\mathbf{S}^{(c-1)}\mathbf{q}_t$。

<!--en:cc29b9e4-->
::: {.slide title="验证循环、对偶与分块形式的等价性"}

<!--en:1b718c47-->
[数值验证]{.kicker}

<!--en:6b4b4ab2-->
在 $T = 512, d_k = d_v = 64$ 下对比顺序 `linear_attention_recurrent`、完整 $T \times T$ 的 `linear_attention_dual` 与 `chunked_linear_attention`（$m \in \{16, 64, 256\}$）：

<!--en:0af3e80b-->
三种算法的相对误差均吻合至 $\sim 10^{-6}$，而分块将峰值工作显存从 $O(T^2)$ 降至 $O(Tm + (T/m)d_v d_k)$。

<!--en:3f70b439-->
::: {.slide title="门控线性注意力（GLA）序列混合器"}

<!--en:dc7d6db5-->
[层架构]{.kicker}

<!--en:5ea195b5-->
- **宽度为 4 的因果卷积 + SiLU**：在外积写入前将相邻的键与值词元 $(t-1, t)$ 绑定在一起。

<!--en:956f11f4-->
- **$\ell_2$ 归一化 $\mathbf{Q}, \mathbf{K}$ 与对数均匀衰减**：保证键为单位范数，并让各头初始视野覆盖 $\tau_h \in [4, 256]$。

<!--en:354fabcf-->
- **逐头 RMSNorm 与 SiLU 门控**：在输出投影 $\mathbf{W}_o$ 前稳定读出尺度。

<!--en:8532f0d7-->
::: {.slide title="多查询联想回忆基准设定"}

<!--en:00ffc4b0-->
[合成压力测试]{.kicker}

<!--en:806ac4e2-->
训练好的神经网络是否遵循针对随机单位键推导的 $O(d_k d_v)$ 容量律？我们在**多查询联想回忆**任务（Arora 等，2024）上进行测试：

<!--en:a4f0b65c-->
- **序列格式**：依次给出 $n$ 个键值对（取自 $128$ 个可能键的互异键词元，各后接取自 $4$ 个类别的值词元），接着为填充词元，最后以随机排列再次给出全部 $n$ 个键作为查询。

<!--en:a66ce3e5-->
::: {.slide title="在固定参数量下改变状态元素数"}

<!--en:a69fdbcb-->
[实验设计与结果]{.kicker}

<!--en:7809603f-->
我们固定宽度 $d = 32$ 的两块 `SeqLM`（约 $37{,}000$ 参数），将其划分为 $h \in \{8, 4, 2\}$ 个维度为 $d_h = 32/h \in \{4, 8, 16\}$ 的头。每个头维护 $d_h \times d_h$ 矩阵，使每层状态总元素数按 $h \cdot d_h^2 \in \{128, 256, 512\}$ 缩放，同时**参数量几乎完全一致**：

<!--en:da2dcc75-->
::: {.slide title="训练好的 GLA 遵循矩阵容量律——直到重绑定"}

<!--en:691c7277-->
[解读召回结果与下一步]{.kicker}

<!--en:5645bf42-->
多查询召回曲线印证了理论缩放律，也暴露了最后一个缺陷：

<!--en:9f5fb2eb-->
- **容量随状态元素数 $h \cdot d_h^2$ 缩放**：在 $4$ 对处，三种头配置均达 $\ge 98\%$ 准确率。在 $64$ 对处，将状态元素数从 $128$（$8 \times 4^2$）翻倍至 $256$（$4 \times 8^2$）使召回率从 $\sim 0.50$ 升至 $\sim 0.75$——未增加任何可训练参数，就在固定准确率下将可召回对数大致翻倍。

<!--en:1102ea04-->
- **加性覆盖缺陷**：由于 $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$ 只能*累加*外积，将已有键 $\mathbf{k}$ 绑定至新值 $\mathbf{v}^{\text{new}}$ 会返回新旧值的叠加。教会矩阵状态**先读后写**是 §{sec_deltanet} 的目标。

<!--en:3245cd82-->
::: {.slide title="概念检验：容量、分块显存与对偶性"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:aa6b5a39-->
尝试解答以下三个问题：

<!--en:5916cec1-->
1. 在宽度 $d = 256$ 下，比较 8 头 `GatedLinearAttention` 层（$d_h = 32$）与 4 头层（$d_h = 64$）的每层状态元素数。哪一种能保存更多键值对，多出几倍？

<!--en:793b0633-->
2. 对于单个 $T = 4{,}096$、$d_k = d_v = 64$ 的头，在 `float32`（$4$ 字节）下，完整 $T \times T$ 对偶掩码 $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$ 占用多少显存？与块大小 $m = 64$ 的分块求值相比如何？

<!--en:6a3e45e9-->
3. 在常数衰减 $a = 0.95$ 下，保留的有效历史键值对数 $1/(1 - a)$ 为多少？$d_k = 64$ 时的最大期望平方干扰 $1/((1 - a^2)d_k)$ 又是多少？

<!--en:557b98b6-->
**解答**：

<!--en:803a563c-->
1. $8$ 个 $32 \times 32$ 的头共保存 $8 \times 1{,}024 = \mathbf{8{,}192\text{ entries}}$；$4$ 个 $64 \times 64$ 的头共保存 $4 \times 4{,}096 = \mathbf{16{,}384\text{ entries}}$——在完全相同的 $W_{qkv}$ 参数量下，**状态元素数翻倍，键值对容量也达到 $\sim 2\times$**。

<!--en:3b09942a-->
2. 完整对偶矩阵：$4{,}096^2 \times 4\text{ B} = \mathbf{64\text{ MB}}$；分块形式（$64$ 个 $64 \times 64$ 掩码 + $64$ 个 $64 \times 64$ 块状态）：$2 \times 64 \times 64^2 \times 4\text{ B} = \mathbf{2\text{ MB}}$（缩小 $32\times$，且随 $T$ 线性缩放）。

<!--en:056b13fc-->
3. 有效窗口：$1/(1 - 0.95) = \mathbf{20\text{ pairs}}$；稳态干扰上界：$1 / ((1 - 0.95^2) \times 64) \approx 1 / (0.0975 \times 64) \approx \mathbf{0.16}$。

<!--en:633073dc-->
::: {.slide title="小结：矩阵状态循环与线性注意力"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:155c8c60-->
| 性质 / 机制 | 数学形式 | 缩放定律与建模角色 |

<!--en:64c7f360-->
| **外积记忆** | $\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top \in \mathbb{R}^{d_v \times d_k}$，$\mathbf{y}_t = \mathbf{S}_t \mathbf{q}_t$ | 与因果线性注意力 $\sum_{s \le t} (\mathbf{k}_s^\top \mathbf{q}_t)\mathbf{v}_s$ 等价 |

<!--en:cd63b668-->
| **随机键干扰** | $\mathbb{E}\|\mathbf{S}\mathbf{k}_j - \mathbf{v}_j\|^2 = (n - 1)/d_k$ | 各向同性误差向码本投影的方差为 $(n-1)/(d_k d_v)$ |

<!--en:583391e8-->
| **召回容量缩放** | 每头 $n_{\max} \propto d_k d_v$（每层 $d^2 / h$） | 等参数量下，更少但更宽的头能按比例存储更多键值对 |

<!--en:e7a535fd-->
| **状态空间对偶（SSD）** | $\mathbf{Y} = (\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top)\mathbf{V}$，$L_{ts} = \prod_{r=s+1}^t a_r$ | 统一衰减矩阵循环与掩码线性注意力 |

<!--en:de2f4c6a-->
| **分块训练** | 长度为 $m$ 的对角 GEMM + $(T/m)$ 步扫描 | 利用非对角衰减块的秩-1 结构实现 $O(T)$ 显存与 Tensor Core 速度 |
