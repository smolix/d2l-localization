<!--en:f389f79e-->
# Transformer 块

<!--en:243267c5-->
自注意力（:numref:`chap_attention`）在序列位置之间混合信息：每个词元的输出是其所关注位置的值向量的加权平均。然而单靠注意力层本身，在加权和周围只施加了线性投影（$W_Q, W_K, W_V, W_O$）。缺少逐位置非线性、残差连接与规范化，单纯堆叠注意力层既无法构建层次化的逐词元特征，也无法跨数十层可靠地传播信号。

<!--en:dd0fd990-->
**Transformer 块** :cite:`Vaswani.Shazeer.Parmar.ea.2017` 将多头注意力与逐位置**前馈网络**（FFN）配对，用加法**残差连接** :cite:`He.Zhang.Ren.ea.2016` 包裹每个子层，并以**层规范化**稳定激活（:numref:`fig_transformer-block`）。三项设计升级将现代 Transformer 块与 2017 年原始版本区分开来：

<!--en:b735c7dc-->
1. **规范化位置**：将规范化从残差流本身（**后置规范化**，post-norm）移至每个子层输入端（**前置规范化**，pre-norm），跨深度保留无衰减的恒等路径。

<!--en:e85f95c2-->
2. **规范化形式**：用均方根层规范化（**`RMSNorm`**）替代均值中心化的 `LayerNorm`，并辅以可选的逐头**查询–键规范化**（`QK-Norm`），以更低的访存带宽开销界定激活与注意力 logit（对数几率，即未规范化分数）。

<!--en:9135e9ae-->
3. **门控前馈网络**：用门控 **`SwiGLU`** 网络（$d_{\textrm{ff}} \approx \frac{8}{3}d$）替代双矩阵 ReLU/GELU 多层感知机（$d_{\textrm{ff}} = 4d$），在完全相同的 $8d^2$ 参数与浮点运算预算下提升表示质量。

<!--en:36d515b2-->
## Transformer 块的组件

<!--en:4f960f94-->
Transformer 块作用于共享的**残差流** $\mathbf{X} \in \mathbb{R}^{B \times n \times d}$（:numref:`sec_what-attention-computes`）。两个连续子层并不覆写 $\mathbf{X}$，而是从流中读取、算出更新，再将结果加回流中：

<!--en:dcd98a4b-->
- **多头注意力**（词元混合）是序列位置相互交互的唯一场所：每个词元查询整个序列（:numref:`sec_multihead-attention`），并将检索到的上下文向量加回自身残差流。

<!--en:76a8fffb-->
- **逐位置前馈网络**（通道混合）对每个词元向量 $\mathbf{x}_i \in \mathbb{R}^d$ 独立施加相同的多层感知机，变换注意力汇聚而来的特征。稠密块中约三分之二的参数驻留在前馈网络中。

<!--en:dcf28fc1-->
在现代 Transformer 采用的**前置规范化**排布（:numref:`fig_transformer-block`）中，每个子层在计算更新前先规范化自身输入：

<!--en:dc8e315a-->
![Transformer 块：注意力与逐位置前馈网络从残差流读取并将结果加回。左为 2017 年排布：规范化直接位于每次加法之后的残差流上。右为现代排布：规范化移至各分支，残差流从输入到输出畅通无阻。](../img/mdl-transformers-block-anatomy.svg)

<!--en:3e8d0762-->
## 规范化

<!--en:b8348ffb-->
### 前置规范化对比后置规范化

<!--en:4e2ee620-->
2017 年原始 Transformer :cite:`Vaswani.Shazeer.Parmar.ea.2017` 与 BERT :cite:`Devlin.Chang.Lee.ea.2018` 采用**后置规范化**，把规范化放在每次加法后的*残差流本身*上：

<!--en:a76eb4ef-->
现代架构为何从 :eqref:`eq_postln-block` 转向 :eqref:`eq_preln-block`？无需训练一步，借助标志位 `pre_norm` 在两种排布间切换的极简块 `MiniBlock`，我们在初始化处便能直接看到差异：

<!--en:bc2135a5-->
### 初始化时的信号传播与词元坍缩

<!--en:11e790d5-->
考虑将一批单位方差随机词元向量 $\mathbf{X}^{(0)} \in \mathbb{R}^{B \times n \times d}$ 送入 $L = 32$ 个刚初始化的块。下文函数 `signal_stats` 重新抽取堆叠中的每个权重矩阵——默认采用 2017 年 Transformer 的 Xavier 初始化，若给定 `std` 则采用 $\mathcal{N}(0, \textrm{std}^2)$ 元素。在每块 $\ell \in \{1, \dots, L\}$ 处，我们追踪三个量：

<!--en:bdc8c7f7-->
1. 跨 $\mathbf{X}^{(\ell)}$ 全部元素的**残差流标准差**；

<!--en:57f46e3e-->
2. **词元离散度**，以跨 $n$ 个序列位置的标准差度量（若全部 $n$ 个词元坍缩为同一向量则归零）；以及

<!--en:50534d1d-->
3. 从堆叠顶部单位标量损失反向传播而来的**查询梯度范数** $\|\partial \mathcal{L} / \partial W_q^{(\ell)}\|_F$：

<!--en:c29f371c-->
后置规范化为何会随深度丧失词元多样性？把每个词元拆为所有词元共享的部分与各自独有的部分：$\mathbf{x}_i = \boldsymbol{\mu} + \boldsymbol{\delta}_i$，其中 $\boldsymbol{\mu} = \frac{1}{n}\sum_j \mathbf{x}_j$ 是跨 $n$ 个位置的均值（:numref:`fig_mdl-transformers-token-collapse`）。初始化时注意力权重近乎均匀，因此每个词元收到几乎相同的更新 $\mathbf{u} \approx \mathbf{W}_o\mathbf{W}_v\boldsymbol{\mu}$：偏差相互抵消，只有均值被传递下去。两次投影各自把输入平方长度乘以 $g^2 = d\sigma^2$（$\sigma^2$ 为权重元素方差），而随机向量 $\mathbf{u}$ 与 $\boldsymbol{\mu}$ 近乎正交。因此共享部分的能量放大 $1 + g^4$ 倍，而偏差维持原状。随后的规范化无力修复这一失衡：它用同一因子重缩放每个词元，虽恢复了残差流长度，却未能恢复均值与偏差之间的比例。

<!--en:9a6bb650-->
![单个后置规范化块中的词元坍缩。每个词元拆分为共享均值 $\boldsymbol{\mu}$ 与各自偏差 $\boldsymbol{\delta}_i$。近乎均匀的注意力向每个词元加上相同更新 $\mathbf{u} \approx \mathbf{W}_o\mathbf{W}_v\boldsymbol{\mu}$，于是只有均值增长。随后的规范化以同一因子重缩放所有词元，从而压缩偏差。图示按 Xavier 初始化（$g = 1$）绘制，此时 $\mathbf{u}$ 与 $\boldsymbol{\mu}$ 等长，缩放因子为 $1/\sqrt{2}$。](../img/mdl-transformers-token-collapse.svg)

<!--en:1e4e7366-->
记 $\rho = n\|\boldsymbol{\mu}\|^2 / \sum_i \|\boldsymbol{\delta}_i\|^2$ 为共享能量与词元特有能量之比，则每块将 $\rho$ 乘以 $1 + g^4$。词元离散度（残差流范数中落在偏差上的比例）为 $s = (1 + \rho)^{-1/2}$，而 $n$ 个独立随机词元的初始值为 $\rho_0 = 1/(n-1)$。经过 $k$ 块后，预期有

<!--en:f7e9a4c4-->
一旦均值占主导，离散度每块按因子 $1/\sqrt{1 + g^4}$ 收缩，在 Xavier 初始化（$g = 1$）下即为 $1/\sqrt{2}$。注意 :eqref:`eq_collapse-rate` 中并未出现前馈网络：它逐词元独立作用，无法分辨均值与偏差，因此对两者之比改动甚微（练习 :exref:`ex_transformer-block-ffn-width-rounding`）。

<!--en:6e39a545-->
在前置规范化（:eqref:`eq_preln-block`）下，残差流从未除以规范化分母：展开 $L$ 块直接得到求和 $\mathbf{X}^{(L)} = \mathbf{X}^{(0)} + \sum_{\ell=1}^{2L} \mathbf{U}^{(\ell)}$。由于 $2L$ 个独立子层输出不断向流中累加方差，未缩放前置规范化流的均方根随深度按 $\sqrt{1 + 2\ell\sigma^2}$ 增长（为使全部 $2L$ 个子层注入的总方差在任意深度 $L$ 下保持 $O(1)$，GPT-2 :cite:`Radford.Wu.Child.ea.2019` 将每块残差输出投影 `W_o` 与 `W_2` 的初始化标准差按 $1/\sqrt{2L}$ 缩放，我们在 :numref:`sec_gpt` 中实现并在练习 :exref:`ex_transformer-block-stream-variance` 中测试）。与此同时，在后置规范化中，BERT :cite:`Devlin.Chang.Lee.ea.2018` 通过以更小标准差 $\sigma = 0.02$ 初始化全部线性权重来放缓 :eqref:`eq_collapse-rate` 的坍缩（在 $d = 256$ 处 $g^2 \approx 0.10$，$g^4 \approx 0.01$）。下面跨 32 块对比这三种配置（`post-norm`、`pre-norm` 与 `post-norm, std 0.02`）：

<!--en:66cc7b98-->
我们将跨块 $k = 1, \ldots, 32$ 测得的词元离散度与两种后置规范化配置的理论预测 :eqref:`eq_collapse-rate`（虚线，$n = 64$）绘制在一起：

<!--en:93166c88-->
在标准 Xavier 后置规范化（`post-norm`）下，词元离散度到第 32 块时坍缩至近乎为零（$\sim 10^{-4}$），与理论预测 :eqref:`eq_collapse-rate` 紧密吻合：序列中所有词元已被挤压为几乎完全相同的向量。实测曲线略低于虚线，源于前馈网络的微小贡献。缩小后置规范化初始化（`post-norm, std 0.02`）足够放缓每块收缩，在 32 块内保住了词元离散度。前置规范化（`pre-norm`）也并非完全免疫，因为其注意力子层同样会向共享均值累加；但随着残差流随深度增长，后续每次更新的相对权重越来越小，离散度衰减极为缓慢：即便在 Xavier 尺度下，经过 32 块仍保留了逾三分之一（不过除非配合 $1/\sqrt{2L}$ 输出投影缩放，残差流均方根会按 $\sqrt{L}$ 增长；见练习 :exref:`ex_transformer-block-stream-variance`）。

<!--en:f45fd701-->
### 初始化时的梯度

<!--en:f7555db1-->
词元坍缩虽是前向传播的性质，却同样决定哪些权重能够学习。下面绘制查询投影梯度范数 $\|\partial \mathcal{L} / \partial W_q^{(\ell)}\|_F$ 随块索引 $\ell \in \{1, \dots, 32\}$ 的变化：

<!--en:32430eb0-->
在 `post-norm` 中，查询梯度在第 1 块最大（约 $10^{-2}$），到第 32 块跌至约 $10^{-9}$。这与深层多层感知机的梯度消失恰好相反——后者是离损失最远的浅层梯度最小。梯度并非在反向传播途中丢失，而是因为深层块在前向传播中所见的输入已然坍缩：一旦进入块的词元几乎重合，每个键得分相同、每个值也相同，移动查询根本改变不了输出。于是查询梯度随词元离散度的平方收缩——一个因子因为得分仅通过偏差 $\boldsymbol{\delta}_i$ 区分，另一个因子因为值亦是如此——键梯度也随之收缩。其余权重则不受影响：第 32 块处 `W_v` 与 `W_o` 的梯度在 `post-norm` 与 `pre-norm` 中处于同一量级（见上文各配置最后一行打印）。

<!--en:8351bfcd-->
在 `pre-norm` 中，$\partial \mathbf{X}^{(L)} / \partial \mathbf{X}^{(\ell)} = I + \cdots$ 里的恒等项 $I$ 将梯度从损失直达每一块。其查询梯度也并非完全均匀：随词元离散度缓慢衰减，跨整叠下降约 30 倍；但在后置规范化损失超过六个数量级之处，它依然稳居 $10^{-3}$ 以上。:citet:`xiong2020layer` 分析了后置规范化 Transformer 在初始化时的另一种失衡——靠近输出端参数梯度过大——并证明这正是后置规范化训练依赖学习率预热而前置规范化无需预热即可训练的原因。

<!--en:bb93ce31-->
### RMSNorm

<!--en:032a9029-->
标准 LayerNorm（:numref:`sec_batch_norm`）用均值 $\mu = \frac{1}{d}\sum_j x_j$ 中心化每个词元向量 $\mathbf{x} \in \mathbb{R}^d$，除以标准差，再施加学得的增益 $\boldsymbol{\gamma}$ 与偏置 $\boldsymbol{\beta}$。:citet:`Zhang.Sennrich.2019` 表明，减均值与加性偏置对训练稳定性贡献甚微，真正起作用的是规范化均方根幅值。舍去 $\mu$ 与 $\boldsymbol{\beta}$ 即得 **RMSNorm**：

<!--en:d9879676-->
其中 $\boldsymbol{\gamma} \in \mathbb{R}^d$ 初始化为全一，$\epsilon = 10^{-5}$。由于 RMSNorm 对每个词元只需做一次平方均值归约 $\frac{1}{d}\sum_j x_j^2$ 而非同时求均值与方差，它减少了显存归约次数，同时保持与 LayerNorm 相当的精度：

<!--en:cbbe1c47-->
### 查询–键规范化（QK-Norm）

<!--en:beb09a8e-->
前置规范化规范化了进入注意力子层的输入 $\mathbf{X}$，但在注意力内部，查询 $\mathbf{Q} = \textrm{Norm}(\mathbf{X})\mathbf{W}_q$ 与键 $\mathbf{K} = \textrm{Norm}(\mathbf{X})\mathbf{W}_k$ 还要乘以学得的投影矩阵 $\mathbf{W}_q, \mathbf{W}_k$。若训练中 $\mathbf{W}_q$ 与 $\mathbf{W}_k$ 的奇异值增长，缩放点积 logit $\mathbf{q}_i^\top \mathbf{k}_j / \sqrt{d_h}$ 会随权重尺度二次方增长，把 softmax 推入梯度消失的独热饱和区 :cite:`Henry.Dachapally.Pawar.ea.2020,Dehghani.Djolonga.Mustafa.ea.2023`。

<!--en:37339a69-->
**QK-Norm** 在计算注意力得分前，对每个头的 $\mathbf{Q}$ 与 $\mathbf{K}$ 施加宽度为 $d_h$ 的 `RMSNorm`。由柯西–施瓦茨不等式，两个单位均方根向量的点积不超过 $d_h$，因此无论 $\|\mathbf{W}_q\|$ 与 $\|\mathbf{W}_k\|$ 长得多大，缩放 logit $\mathbf{q}_i^\top \mathbf{k}_j / \sqrt{d_h}$ 的幅值恒不超过 $\sqrt{d_h}$（且随机方向下保持单位方差）：

<!--en:3cc4f5fd-->
无 QK-Norm 时，将 $Q$ 与 $K$ 放大 $\lambda = 4\times$ 和 $\lambda = 16\times$ 会使 logit 标准差二次方飙升（$\approx 16$ 与 $\approx 256$），softmax 熵坍缩趋零；对 $Q$ 与 $K$ 施加 `rms_norm` 后，logit 离散度与注意力熵对权重尺度完全不变。

<!--en:ca6d3eb0-->
## 前馈网络：从 GELU 到 SwiGLU

<!--en:d639a04d-->
原始 Transformer 的前馈网络是一个两层多层感知机，将通道宽度从 $d$ 扩展至 $d_{\textrm{ff}} = 4d$，施加按元素激活（:citet:`Vaswani.Shazeer.Parmar.ea.2017` 中为 $\textrm{ReLU}$，GPT-2 与 BERT 中为 $\textrm{GELU}$），再投影回 $d$：

<!--en:b0fa6e7c-->
共用 $2 \cdot d \cdot 4d = 8d^2$ 个权重参数。

<!--en:f916b73a-->
继 :citet:`Dauphin.Fan.Auli.ea.2017` 与 :citet:`Shazeer.2020` 之后，现代 Transformer 用无偏置 **SwiGLU** 门控线性单元替代 :eqref:`eq_ffn`：先对 $\textrm{SiLU}$ 激活的门控投影 $\mathbf{x}\mathbf{W}_g$（$\textrm{SiLU}(z) = z \sigma(z)$）与线性升维投影 $\mathbf{x}\mathbf{W}_1$ 取按元素乘积，再用 $\mathbf{W}_2$ 投影回 $\mathbb{R}^d$：

<!--en:618dc43c-->
由于 `SwiGLU` 使用*三个*形状为 $d \times d_{\textrm{ff}}$（$\mathbf{W}_g, \mathbf{W}_1$）与 $d_{\textrm{ff}} \times d$（$\mathbf{W}_2$）的矩阵，取 $d_{\textrm{ff}} = \operatorname{round}(\frac{8}{3}d)$ 给出 $3 d d_{\textrm{ff}} \approx 8d^2$，精确匹配 $4d$ GELU 多层感知机的参数量与浮点运算数：

<!--en:68a0e4ca-->
## 可配置的 `TransformerBlock`

<!--en:8df01549-->
现在我们组装 `TransformerBlock`，集前置或后置规范化排布（`pre_norm`）、`RMSNorm` 或 `LayerNorm`（`norm`）、`SwiGLU` 或 `GELU` 前馈网络（`act`）、偏置开关（`bias`）以及可插拔 `attn_factory` 与 `ffn_factory` 钩子于一体（使后续小节无需重写块即可在 :numref:`sec_gpt` 中接入因果 RoPE 注意力，或在 :numref:`sec_moe` 中接入混合专家层）：

<!--en:bb6567af-->
### 参数量计数

<!--en:e774321e-->
在 $d = 256, H = 8$ 处对比默认现代块（`RMSNorm`、`SwiGLU`、`bias=False`）与 2017/GPT-2 变体（`GELU`、`LayerNorm`、`bias=True`），证实每种配置均含 $\approx 12 d^2 = 786{,}432$ 个参数（注意力占 $4d^2$，FFN 占 $8d^2$）：

<!--en:30ac03ff-->
## 小结

<!--en:d646c5ec-->
**Transformer 块**将**词元混合**（跨序列位置的多头注意力）与**通道混合**（跨 $d$ 个特征的逐位置前馈网络）分离，并把两项更新都加回共享残差流。**前置规范化**（:eqref:`eq_preln-block`）仅规范化每个子层的输入，使残差流保持无阻断的恒等路径，而**后置规范化**（:eqref:`eq_postln-block`）直接规范化残差流本身；在 Xavier 尺度下，深层后置规范化堆叠会以指数速度丧失词元间差异（:eqref:`eq_collapse-rate`）并令上层块的查询与键梯度枯竭，而将每块残差输出投影（`W_o` 与 `W_2`）按 $1/\sqrt{2L}$ 缩放可在任意深度 $L$ 下保持前置规范化流方差为 $O(1)$。现代块将舍去 LayerNorm 减均值与加性偏置的 **RMSNorm**（:eqref:`eq_rmsnorm`）与逐头 **QK-Norm** 搭配，借助柯西–施瓦茨不等式在投影权重任意增长下界定注意力 logit。最后，**SwiGLU**（:eqref:`eq_swiglu`）以宽度 $d_{\textrm{ff}} = \operatorname{round}(\frac{8}{3}d)$ 的三矩阵门控乘积取代双矩阵 $4d$ 前馈网络，匹配标准 FFN 的 $8d^2$ 参数与浮点运算预算。

<!--en:2294243a-->
## 练习

<!--en:ede77121-->
1. **RMSNorm 的尺度不变性及其雅可比矩阵**。设 $\mathbf{y} = \textrm{RMSNorm}(\mathbf{x})$ 按 :eqref:`eq_rmsnorm` 作用，其中 $\epsilon = 0$、$\boldsymbol{\gamma} = \mathbf{1}$。
   1. 证明对任意标量 $c > 0$ 均有 $\textrm{RMSNorm}(c\mathbf{x}) = \textrm{RMSNorm}(\mathbf{x})$。
   2. 对 $\mathbf{y} = \sqrt{d}\, \mathbf{x} / \|\mathbf{x}\|_2$ 求导，证明其雅可比矩阵为 $J(\mathbf{x}) = \frac{\sqrt{d}}{\|\mathbf{x}\|_2}\bigl(\mathbf{I} - \frac{\mathbf{x}\mathbf{x}^\top}{\|\mathbf{x}\|_2^2}\bigr)$，并验证 $J(\mathbf{x})\mathbf{x} = \mathbf{0}$。为何任意平行于 $\mathbf{x}$ 的径向扰动都必然落在 $J(\mathbf{x})$ 的零空间内？

<!--en:c581ee64-->
2. **展开残差流与梯度恒等路径**。将 $L$ 块前置规范化堆叠中的 $2L$ 个子层编号为 $f_1, f_2, \dots, f_{2L}$，其中奇数索引为注意力子层、偶数索引为 FFN 子层。
   1. 展开 :eqref:`eq_preln-block`，将 $\mathbf{X}^{(L)}$ 显式写作 $\mathbf{X}^{(0)} + \sum_{m=1}^{2L} f_m(\textrm{Norm}(\mathbf{X}^{(m-1)/2}))$。
   2. 应用链式法则将 $\partial \mathbf{X}^{(L)} / \partial \mathbf{X}^{(0)}$ 写为 $2L$ 个雅可比矩阵之积，展开主阶项，并将所得恒等项 $\mathbf{I}$ 与后置规范化中每个因子都被 $J_{\textrm{Norm}}$ 左乘的乘积对比。

<!--en:a9c38797-->
3. **`TransformerBlock` 内的 QK-Norm**。编写一个包装 `d2l.MultiHeadAttention` 的 `attn_factory`，在计算注意力得分前对每个头的查询与键施加宽度为 `d // h` 的 RMSNorm。在将投影权重放大 $4\times$（或 $16\times$）的 16 块堆叠上验证注意力熵始终远离零。

<!--en:9cad4238-->
4. **跨深度的残差流方差预算**。在前置规范化排布中，每个子层都向残差流添加一次更新。修改 `signal_stats`，使 `W_o` 与 `W_2` 按标准差 $0.02/\sqrt{2L}$ 抽取而其余矩阵按标准差 $0.02$ 抽取，并在 $L \in \{8, 16, 32, 64\}$ 上与所有矩阵均取标准差 $0.02$ 对比。验证不缩放时最终流均方根随 $L$ 增长，而在 $1/\sqrt{2L}$ 规则下保持近似恒定。
   :exlabel:`ex_transformer-block-stream-variance`

<!--en:b6f90639-->
5. **词元坍缩速率**。预测式（:eqref:`eq_collapse-rate`）中不含 FFN 因子，理由是只有注意力子层在词元间混合，而 FFN 逐位置作用。
   1. 修改 `MiniBlock` 跳过注意力子层（$\mathbf{H} = \textrm{Norm}(\mathbf{X})$），仅运行后置规范化 FFN，并重跑 `signal_stats(pre_norm=False)`（删去其中的梯度行，因不再使用注意力权重）。32 块后还剩多少词元离散度？
   2. 接着跳过 FFN 而保留注意力子层。在 $k = 8, 16, 32$ 处实测离散度与 :eqref:`eq_collapse-rate` 有多接近？
   3. 纯 FFN 堆叠确实会轻微收缩。GELU 的哪条性质使逐位置网络也会给所有词元加上一个共同的小向量？
   :exlabel:`ex_transformer-block-ffn-width-rounding`

<!--en:3cce5cba-->
[讨论](https://d2l.discourse.group/t/36774)

<!--en:26de144d-->
Transformer 块：前置规范化、SwiGLU 与信号传播<br>**残差流 · 前置对比后置规范化 · 词元坍缩 · RMSNorm 与 QK-Norm · SwiGLU · 12d² 参数普查**

<!--en:ddf34141-->
::: {.slide title="为何单纯堆叠注意力在深层会失效"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:3bca3ab5-->
- **缺少逐词元非线性**：若注意力层之间没有逐位置前馈网络，线性投影在每个词元的通道上会塌缩为单个低秩映射。

<!--en:e7849f3e-->
- **词元坍缩与梯度枯竭**：以 Xavier 初始化堆叠 $L = 32$ 个后置规范化块会使词元离散度坍缩至 $\sim 10^{-4}$，并将第 32 块的查询梯度 $\|\partial \mathcal{L} / \partial \mathbf{W}_q^{(32)}\|_F$ 压低至 $\sim 10^{-9}$。

<!--en:fd196e07-->
::: {.slide title="残差流上的词元混合对比通道混合"}

<!--en:37774c41-->
[块解剖]{.kicker}

<!--en:a9005933-->
- **共享残差流 $\mathbf{X} \in \mathbb{R}^{B \times n \times d}$**：每个子层并非覆写表示，而是从流中读取、算出 $\mathbb{R}^{B \times n \times d}$ 中的更新再加回。

<!--en:b15b71b1-->
- **多头注意力（词元混合）**：序列位置 $1, \dots, n$ 之间通信的*唯一*算子（$4d^2$ 参数）。

<!--en:87e27c8f-->
- **逐位置前馈网络（通道混合）**：对每个词元向量 $\mathbf{x}_i \in \mathbb{R}^d$ 独立施加相同的多层感知机，变换注意力收集的上下文（$8d^2$ 参数，占整块三分之二）。

<!--en:03cf153e-->
::: {.slide title="规范化位置：后置规范化对比前置规范化"}

<!--en:c0dae5ea-->
[规范化位置]{.kicker}

<!--en:ba828e07-->
- **后置规范化（2017 / BERT）**：将规范化直接放在主残差流上：
  $$\mathbf{H} = \mathrm{Norm}_1(\mathbf{X} + \mathrm{Attn}(\mathbf{X})), \quad \mathbf{Y} = \mathrm{Norm}_2(\mathbf{H} + \mathrm{FFN}(\mathbf{H}))$$

<!--en:62335f5d-->
- **前置规范化（GPT-2 / Llama / Qwen）**：将规范化移至每个子层输入分支，使主残差流畅通无阻：
  $$\mathbf{H} = \mathbf{X} + \mathrm{Attn}(\mathrm{Norm}_1(\mathbf{X})), \quad \mathbf{Y} = \mathbf{H} + \mathrm{FFN}(\mathrm{Norm}_2(\mathbf{H}))$$

<!--en:755cfb88-->
::: {.slide title="后置规范化与前置规范化仅差两行代码"}

<!--en:ce0f4436-->
[实现]{.kicker}

<!--en:5d873470-->
诊断模块 `MiniBlock` 对两种排布使用完全相同的权重，仅切换 `norm1` 与 `norm2` 包裹的是残差和还是分支输入：

<!--en:45f2a54f-->
由于未训练的 $L$ 块堆叠是一个确定性随机函数，可在初始化（$t = 0$）处直接测量两种排布如何传播信号方差、词元间多样性与梯度。

<!--en:8041dbf5-->
::: {.slide title="后置规范化为何随深度把词元挤到一起"}

<!--en:7b76940e-->
[词元坍缩机制]{.kicker}

<!--en:6d16f412-->
- 将每个词元向量分解为序列均值 $\boldsymbol{\mu} = \frac{1}{n}\sum_j \mathbf{x}_j$ 与词元特有偏差 $\boldsymbol{\delta}_i$：$\mathbf{x}_i = \boldsymbol{\mu} + \boldsymbol{\delta}_i$。

<!--en:b1fd1ba4-->
- **随机注意力强化 $\boldsymbol{\mu}$**：均匀初始权重给每个词元加上 $\mathbf{W}_o\mathbf{W}_v\boldsymbol{\mu}$，而偏差 $\boldsymbol{\delta}_i$ 相互抵消。

<!--en:517d8b6d-->
- **后置规范化向下重缩放**：所有词元同除以一个因子虽恢复了流长度，却在每层把 $\boldsymbol{\delta}_i$ 相对 $\boldsymbol{\mu}$ 压小（`LayerNorm` 中心化的是*通道*，而非词元）。

<!--en:c5b14f15-->
::: {.slide title="预测词元坍缩的指数速率"}

<!--en:de057a66-->
[数学推导]{.kicker}

<!--en:ee777553-->
- 设 $\rho = n\|\boldsymbol{\mu}\|^2 / \sum_{i=1}^n \|\boldsymbol{\delta}_i\|^2$ 为共有能量与特有能量之比，则相对词元离散度为 $s = (1 + \rho)^{-1/2}$。

<!--en:8ba6b756-->
- 记单次投影方差增益 $g^2 = d\sigma^2$，每块后置规范化按 $\rho \mapsto (1 + g^4)\rho$ 放大：
  $$s_k \approx \left(1 + \frac{(1 + g^4)^k}{63}\right)^{-1/2}$$

<!--en:f722f38b-->
::: {.slide title="实测词元离散度与解析律吻合"}

<!--en:63718f6d-->
[实验验证]{.kicker}

<!--en:0a5054d9-->
- **后置规范化 + Xavier（`C0`）**：词元离散度随深度指数衰减，第 32 块跌至 $\sim 10^{-4}$（略低于纯注意力虚线，因为 `GELU` 的正均值在 FFN 中也添加了少量共享向量）。

<!--en:c1be2f73-->
- **后置规范化 + $\mathcal{N}(0, 0.02^2)$（`C2`）**：小权重使 $g^4 \approx 0.01$，在宽度 $d = 256$ 下跨 32 层保持词元离散度 $0.97$。

<!--en:f14628e7-->
- **前置规范化 + Xavier（`C1`）**：即便采用大 Xavier 权重（$g = 1$），前置规范化仍保留可观的词元多样性（$s_{32} \approx 0.37$），不发生指数坍缩。

<!--en:0c156638-->
::: {.slide title="陷阱：固定权重尺度 0.02 会随模型宽度增长"}

<!--en:af5b852a-->
[宽度缩放陷阱]{.kicker}

<!--en:131ee3a1-->
- 对固定元素方差 $\sigma^2 = 0.02^2$ 的 $\mathbf{W} \in \mathbb{R}^{d \times d}$，单次投影方差增益随宽度 $d$ 线性增长：
  $$g^2 = d \sigma^2 = 0.0004\,d$$

<!--en:42e34be6-->
- 固定 $\sigma = 0.02$ 仅在 $d \ll 2{,}500$ 时才算小；在前沿宽度（$d = 4{,}096$）处，$g^2 = 1.64 > 1$ 使后置规范化堆叠比 Xavier 坍缩得更快。

<!--en:ab1747ed-->
::: {.slide title="词元坍缩令查询与键梯度枯竭"}

<!--en:f410a91e-->
[反向信号传播]{.kicker}

<!--en:a02928ae-->
- **顶部 $\mathbf{W}_q, \mathbf{W}_k$ 梯度消失**：当进入第 32 块的词元 $\mathbf{x}_1, \dots, \mathbf{x}_n$ 几乎相同时，微调 $\mathbf{W}_q$ 或 $\mathbf{W}_k$ 会同步平移所有注意力得分，softmax 加权平均纹丝不动（$\|\nabla_{\mathbf{W}_q^{(32)}} \mathcal{L}\|_F \sim 10^{-9}$）。

<!--en:96c2d2a6-->
- **并非反向衰减**：后置规范化的 $\mathbf{W}_q$ 梯度在第 1 块最大（$\sim 10^{-2}$），并随词元离散度的平方收缩；第 32 块的 $\mathbf{W}_v$ 与 $\mathbf{W}_o$ 梯度与前置规范化同量级。**前置规范化**（`C1`）跨 32 块仅下降约 30 倍，而非逾六个数量级。

<!--en:887544c3-->
::: {.slide title="展开前置规范化流与 1/√(2L) 残差缩放"}

<!--en:ee2de8be-->
[前置规范化方差控制]{.kicker}

<!--en:88fa45c7-->
- 展开 $L$ 个前置规范化块呈现一条无阻断的恒等高速公路：
  $$\mathbf{X}^{(L)} = \mathbf{X}^{(0)} + \sum_{\ell=1}^{L} \bigl(\mathrm{Attn}_\ell(\mathrm{Norm}(\mathbf{X}^{(\ell-1)})) + \mathrm{FFN}_\ell(\mathrm{Norm}(\mathbf{H}^{(\ell)}))\bigr)$$

<!--en:d265f579-->
- **GPT-2 的 $1/\sqrt{2L}$ 缩放规则**：将每块两个残差写入矩阵（`W_o` 与 `W_2`）的初始标准差乘以 $1/\sqrt{2L}$，使任意深度 $L$ 下的累积流方差 $\sum_{m=1}^{2L} \frac{\sigma^2}{2L} = \sigma^2 = O(1)$。

<!--en:6bdb215e-->
::: {.slide title="RMSNorm：舍去减均值以提速"}

<!--en:d25cce71-->
[规范化形式]{.kicker}

<!--en:2925b450-->
Zhang 与 Sennrich（2019）证明，`LayerNorm` 的稳定性源于约束均方根幅值，而非减去通道均值 $\mu = \frac{1}{d}\sum_j x_j$：

<!--en:10844088-->
**缩放对比平移不变性**：两者均对正缩放（$\mathbf{x} \mapsto 3\mathbf{x}$）不变，而加常数平移（$\mathbf{x} \mapsto \mathbf{x} + 10$）会改变 `RMSNorm` 但不改变 `LayerNorm`。舍去 $\mu$ 与 $\boldsymbol{\beta}$ 为每个词元省去一遍 HBM 归约。

<!--en:36fa3566-->
::: {.slide title="查询–键规范化（QK-Norm）界定 Logit"}

<!--en:0821ecab-->
[注意力稳定性]{.kicker}

<!--en:f7c75717-->
- **Logit 二次方膨胀**：若训练中 $\mathbf{W}_q$ 与 $\mathbf{W}_k$ 的谱范数增长 $\lambda$ 倍，注意力 logit $\mathbf{q}_i^\top \mathbf{k}_j / \sqrt{d_h}$ 会按 **$\lambda^2$** 增长，导致 softmax 饱和。

<!--en:0d385a2e-->
- **逐头 `QK-Norm`**：对查询与键施加宽度 $d_h$ 的 `RMSNorm` 强制 $\|\hat{\mathbf{q}}_i\|_2 = \|\hat{\mathbf{k}}_j\|_2 = \sqrt{d_h}$，由柯西–施瓦茨不等式施加硬上界：
  $$\frac{|\hat{\mathbf{q}}_i^\top \hat{\mathbf{k}}_j|}{\sqrt{d_h}} \le \sqrt{d_h}$$

<!--en:71030f11-->
::: {.slide title="QK-Norm 下 Logit 与熵的实验不变性"}

<!--en:7a0e5db5-->
[QK-Norm 验证]{.kicker}

<!--en:18b06421-->
在 $n = 64$ 个随机词元（$d_h = 64$，均匀熵 $\ln 64 \approx 4.16$ 奈特）上将 $\mathbf{W}_q$ 与 $\mathbf{W}_k$ 放大 $\lambda \in \{1, 4, 16\}$ 倍，展示 softmax 坍缩与 `QK-Norm` 恢复：

<!--en:1175030b-->
::: {.slide title="QK-Norm 使 Logit 离散度与熵保持固定"}

<!--en:7a0e5db5-2-->
[QK-Norm 验证]{.kicker}

<!--en:df5cff3c-->
无 `QK-Norm` 时，$16\times$ 权重增长使 logit 标准差膨胀 $16^2 = 256\times$，注意力熵坍缩至 $\approx 0.01\text{--}0.03$ 奈特（独热）；启用 `QK-Norm` 后，logit 离散度（$\approx 1.0$）与熵（$\approx 3.7$）完全不变。

<!--en:ef75e1ef-->
::: {.slide title="作为键值记忆的前馈网络"}

<!--en:d1fa7d93-->
[通道混合]{.kicker}

<!--en:30ec0071-->
- 用 $\mathbf{W}_1$ 的列 $\mathbf{w}_{1,j} \in \mathbb{R}^d$ 与 $\mathbf{W}_2$ 的行 $\mathbf{w}_{2,j} \in \mathbb{R}^d$ 写出两层 FFN，可揭示其内容寻址记忆库本质（Geva 等，2021）：
  $$\mathrm{FFN}_{\mathrm{GELU}}(\mathbf{x}) = \sum_{j=1}^{4d} \mathrm{GELU}(\mathbf{x}^\top \mathbf{w}_{1,j})\, \mathbf{w}_{2,j}$$

<!--en:62aa7037-->
- **主导参数占比**：两个 $d \times 4d$ 矩阵占有 $8d^2$ 参数（GPT-2 Small 每块 $3{,}072$ 个检测器槽位）。

<!--en:c3d7788e-->
::: {.slide title="从 GELU 多层感知机到门控 SwiGLU 网络"}

<!--en:05e292cd-->
[门控前馈网络]{.kicker}

<!--en:0e6886c9-->
- 现代 Transformer 用无偏置门控 **`SwiGLU`** 网络取代双矩阵 `GELU` 多层感知机（Shazeer，2020）：
  $$\mathrm{FFN}_{\mathrm{SwiGLU}}(\mathbf{x}) = \bigl(\mathrm{SiLU}(\mathbf{x}\mathbf{W}_g) \odot (\mathbf{x}\mathbf{W}_1)\bigr)\mathbf{W}_2$$

<!--en:091bf24c-->
- **匹配 $8d^2$ 预算**：将隐藏宽度从 $4d$ 缩至 $d_{\text{ff}} = \operatorname{round}(\frac{8}{3}d)$，使 3 矩阵参数量保持 $3 \times d \times \frac{8}{3}d = 8d^2$。

<!--en:37fb06bc-->
::: {.slide title="单个参数匹配类容纳两种 FFN 变体"}

<!--en:12e5b97f-->
[FeedForward 实现]{.kicker}

<!--en:aea5dd9f-->
`FeedForward` 模块在完全相同的 $8d^2$ 参数与浮点运算预算下，于 $4d$ `GELU` 多层感知机与 $\frac{8}{3}d$ `SwiGLU` 网络之间无缝切换：

<!--en:9ff50588-->
在 $d = 256$ 处，`act='gelu'` 含 $2 \times 256 \times 1024 = 524{,}288$ 个参数，而 `act='swiglu'` 含 $3 \times 256 \times 683 = 524{,}544$ 个参数（因 $\frac{8}{3}\cdot 256 = 682.67 \to 683$ 取整而为 $8.004\,d^2$）。

<!--en:61b15b2f-->
::: {.slide title="单个可配置 TransformerBlock 与参数普查"}

<!--en:3deca60b-->
[统一块与参数普查]{.kicker}

<!--en:a4a7966c-->
`TransformerBlock` 统一了 `norm`（`'rms'` 或 `'layer'`）、`act`（`'swiglu'` 或 `'gelu'`）、`pre_norm`、`bias` 以及可插拔 `attn_factory` / `ffn_factory` 钩子，始终持有 $\approx 12d^2$ 个参数：

<!--en:c0bba112-->
**$12d^2$ 经验法则**：在 $H_{\text{kv}} = H$ 的每个稠密块中，多头注意力占 **$4d^2$** 参数（$\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v, \mathbf{W}_o$），FFN 占 **$8d^2$** 参数，合计每层 **$12d^2$**（GPT-2 的 $d = 768$ 下每块 $7.08\text{M}$）。

<!--en:f4f3c16f-->
::: {.slide title="概念自测：设计 Transformer 块"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:38a668a3-->
推演以下三道设计题：

<!--en:361209a4-->
1. **不公平消融陷阱**：研究者在 $d = 768$ 处将 $4d$ `GELU` FFN 替换为 `SwiGLU` FFN，却忘了把隐藏宽度从 $4d = 3{,}072$ 改为 $\frac{8}{3}d = 2{,}048$。他们每块无意间多加了多少参数？

<!--en:7a60198c-->
2. **`QK-Norm` 缩放**：无 `QK-Norm` 时，将 $\mathbf{W}_q$ 与 $\mathbf{W}_k$ 乘以 $\lambda = 8$ 会把注意力 logit 标准差放大多少倍？启用 `QK-Norm` 后又是多少倍？

<!--en:77c416a9-->
3. **深度缩放**：在 32 块前置规范化模型中，GPT-2 将 $\mathbf{W}_o$ 与 $\mathbf{W}_2$ 的初始标准差乘以什么因子？

<!--en:557b98b6-->
**答案**：

<!--en:ca381658-->
1. **每块多出 $+4d^2 \approx 2.36\text{M}$ 参数**（$12d^2 = 7.08\text{M}$ 对比 $8d^2 = 4.72\text{M}$，FFN 规模膨胀 $50\%$），将架构优劣与模型容量混淆在一起。

<!--en:fb855a40-->
2. 无 `QK-Norm` 时为 **$\lambda^2 = 64\times$**（将 softmax 推向独热）；启用 `QK-Norm` 后为 **$1\times$（不变）**。

<!--en:8bcfa971-->
3. **$1 / \sqrt{2L} = 1 / \sqrt{64} = 1/8 = 0.125$**，使全部 $2L = 64$ 条残差分支的方差之和维持 $O(1)$。

<!--en:94e38d41-->
::: {.slide title="小结：Transformer 块的解剖与稳定性"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:315df129-->
- **词元混合（$4d^2$）+ 通道混合（$8d^2$）**：多头注意力与 `SwiGLU` FFN（$d_{\text{ff}} = \frac{8}{3}d$）每块合计 $12d^2$ 参数。

<!--en:ad760aa0-->
- **前置规范化 + $1/\sqrt{2L}$ 输出缩放**：保留恒等梯度高速公路，同时跨深度 $L$ 维持累积流方差 $O(1)$。

<!--en:19742837-->
- **`RMSNorm` 与 `QK-Norm`**：高速尺度规范化与柯西–施瓦茨 logit 界（$\le \sqrt{d_h}$）。
