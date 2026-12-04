<!--en:eff35701-->
# 注意力打分与掩码

<!--en:79bcc1ee-->
在 :numref:`sec_attention-pooling` 中，注意力权重由输入空间欧氏距离上的固定高斯核决定。然而在序列模型中，相似度必须靠学习获得——寻找主语的动词需要的是扮演该句法角色的词，而非原始嵌入最接近的词。将软查找转化为可训练网络层会引出两个问题：该层应计算何种打分函数 $a(\mathbf{q}, \mathbf{k})$，以及哪些查询–键对应当被排除在查找之外？

<!--en:765f696d-->
由于读取 $n = 1{,}024$ 个词元的单个头每条序列就要评估 $n^2 = 1{,}048{,}576$ 个查询–键对，打分必须开销低廉，并能干净地映射到矩阵乘法硬件上。此外，无效对——例如变长小批量中的填充词元，或自回归语言模型中的未来词元——必须在规范化前置零。

<!--en:360b0c97-->
本节推导*缩放点积注意力*（$\mathbf{q}^\top\mathbf{k}/\sqrt{d}$），阐明 $1/\sqrt{d}$ 因子如何在初始化时防止 softmax 饱和，实现布尔掩码与掩码组合，并展示可学习注意力如何仅凭输出监督恢复序列对齐。

<!--en:cc1a6ca7-->
## 点积注意力

<!--en:e084fc70-->
展开 :numref:`sec_attention-pooling` 中单位带宽高斯核的负平方距离，会得到一个内积项加上两个平方范数项：

<!--en:2d46eee9-->
由于 $-\tfrac{1}{2}\|\mathbf{q}\|^2$ 对所有键 $i$ 都相同，softmax 规范化会将其消去。若所有键的范数相等，$-\tfrac{1}{2}\|\mathbf{k}_i\|^2$ 同样相消。即便键范数各不相同，仍舍去两个范数项便得到*点积得分* $\mathbf{q}^\top \mathbf{k}_i$。与惩罚大 $\|\mathbf{k}_i\|$ 的高斯核不同，点积允许键的范数充当乘法先验：更长的键会从每个与其对齐的查询那里吸引更大的权重（练习 :exref:`ex_queries-keys-values-average-two-values`c）。

<!--en:eedb06e3-->
早期的神经机器翻译模型转而采用单隐藏层多层感知机，称为*加性注意力* :cite:`Bahdanau.Cho.Bengio.2014`：

<!--en:8f9827da-->
其中 $\mathbf{W}_q \in \mathbb{R}^{r \times d_q}$、$\mathbf{W}_k \in \mathbb{R}^{r \times d_k}$ 为学得的矩阵，$\mathbf{w}_v \in \mathbb{R}^{r}$ 为权重向量。尽管加性打分与点积打分的渐近运算量相近（对 $n$ 个查询与 $m$ 个键分别为 $O(nmr)$ 对比 $O(nmd)$），但加性注意力必须物化一个 $n \times m \times r$ 的隐藏激活张量并按元素施加 $\tanh$。点积注意力则用单次矩阵乘法 $\mathbf{Q}\mathbf{K}^\top$ 即可算出全部 $n \times m$ 个得分。双线性得分的表达形式不如多层感知机一般，但当查询与键本身由学得的投影 $(\mathbf{W}_q \mathbf{q})^\top (\mathbf{W}_k \mathbf{k})$ 生成时，这一差别在实践中并无实质影响（另见练习 :exref:`ex_attention-scoring-additive-near-zero`）。

<!--en:71931340-->
还剩一个关键的缩放因子。设 $\mathbf{q}, \mathbf{k} \in \mathbb{R}^d$ 的各坐标为均值 $0$、方差 $1$ 的独立随机变量，则每一项 $q_j k_j$ 的均值为 $0$、方差为 $1$，于是总和 $\mathbf{q}^\top \mathbf{k}$ 的均值为 $0$、方差为 $d$（$d = 64$ 时标准差为 $8$）。为了防止大维度 $d$ 下的巨大点积把 softmax 推入梯度消失区间，:citet:`Vaswani.Shazeer.Parmar.ea.2017` 将其除以 $\sqrt{d}$ 以恢复单位方差，得到*缩放点积*得分：

<!--en:f42d7a71-->
这里的 $1/\sqrt{d}$ 扮演了 :numref:`sec_attention-pooling` 中逆温度 $1/\sigma^2$ 的角色，并随向量宽度 $d$ 自动校准。随后经 softmax 规范化得到注意力权重

<!--en:1adb1c4c-->
以及输出 $\sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\, \mathbf{v}_i$。

<!--en:7bf4dd3f-->
### 实例演算

<!--en:5b1b13f5-->
设 $d = 4$（从而 $1/\sqrt{d} = 1/2$），包含两个查询与三个键值对：

<!--en:f0c0bafc-->
1. *得分*：$\mathbf{q}_1$ 与三个键的原始点积为 $(4, 0, 0)$；$\mathbf{q}_2$ 为 $(0, 2, 2)$。

<!--en:505fc8f6-->
2. *缩放*：除以 $\sqrt{4} = 2$ 得到 $(2, 0, 0)$ 与 $(0, 1, 1)$。

<!--en:fdae2e2b-->
3. *Softmax*：$\mathbf{q}_1$ 分配权重 $\big(e^2/(e^2 + 2),\, 1/(e^2 + 2),\, 1/(e^2 + 2)\big) \approx (0.787, 0.107, 0.107)$；$\mathbf{q}_2$ 分配权重 $\big(1/(1 + 2e),\, e/(1 + 2e),\, e/(1 + 2e)\big) \approx (0.155, 0.422, 0.422)$。

<!--en:3b6ef542-->
4. *加权和*：$\mathbf{o}_1 = 0.787\,\mathbf{v}_1 + 0.107\,\mathbf{v}_2 + 0.107\,\mathbf{v}_3 \approx (0.893, 0.213)$，$\mathbf{o}_2 \approx (0.578, 0.845)$。

<!--en:916f53f1-->
即便是正交键也会分得非零的 softmax 权重（$0.107$），而在查询活跃坐标上打平的键（$\mathbf{q}_2$ 下的 $\mathbf{k}_2$ 与 $\mathbf{k}_3$）则平分剩余权重。若省略 $1/2$ 缩放因子，$\mathbf{q}_1$ 落在 $\mathbf{k}_1$ 上的权重会从 $0.787$ 锐化至 $e^4/(e^4 + 2) \approx 0.96$。

<!--en:7502f5a3-->
### 得分方差与 $1/\sqrt{d}$ 因子

<!--en:31410242-->
当某一个得分大幅领先其余所有得分时，权重向量 $\boldsymbol{\alpha}$ 逼近独热向量，softmax 发生*饱和*。$\boldsymbol{\alpha} = \mathrm{softmax}(\mathbf{a})$ 的雅可比矩阵

<!--en:0e391e57-->
在 $\boldsymbol{\alpha}$ 趋近独热时收敛至零矩阵（练习 :exref:`ex_attention-scoring-softmax-jacobian`）。在饱和行中，反向传播到得分的梯度趋于消失，使未被选中的键在训练中难以重新获得权重。

<!--en:347a7a9e-->
我们可以在标准正态随机查询（$2{,}048$ 个查询，各自关注 $64$ 个随机键）上跨维度 $d \in \{4, \ldots, 512\}$ 度量这一效应，比较未缩放得分与按 $1/\sqrt{d}$ 缩放的得分。$64$ 个键上的均匀权重熵为 $\log 64 \approx 4.16$ 奈特，而独热分布的熵为 $0$。

<!--en:8c243bad-->
在对数轴上将头宽度 $d$ 从 $4$ 扫描至 $512$ 表明，未缩放点积注意力随 $d$ 增大迅速发生熵坍缩，而按 $1/\sqrt{d}$ 缩放在所有宽度上都能使注意力熵保持平直：

<!--en:3ca69b1c-->
下表汇总了五个宽度下的熵、平均最大权重与 softmax 雅可比矩阵的平均 Frobenius 范数。

<!--en:72db801b-->
采用 $1/\sqrt{d}$ 缩放后，熵在所有宽度上均稳定在 $\log 64 - \tfrac{1}{2} \approx 3.66$ 奈特附近（练习 :exref:`ex_attention-scoring-entropy-of-random-scores`），最大权重 $\approx 0.11$，雅可比范数 $\approx 0.18$。若不缩放，得分标准差按 $\sqrt{d}$ 增长：到 $d = 512$ 时，熵坍缩至 $\approx 0.2$ 奈特，随机初始化下排第一的键便独揽超过 $90\%$ 的权重，雅可比范数跌去一半。按 $1/\sqrt{d}$ 缩放将初始 softmax 锐度与头宽度解耦，同时仍允许学得的投影在训练中自由锐化权重（一旦查询与键对齐，点积按 $O(d)$ 增长，这正是 :numref:`sec_scaling` 中最大更新参数化采用 $1/d$ 缩放的动因）。许多近期模型甚至不再把温度交给投影控制：它们将查询与键规范化为单位长度，并将得分尺度作为独立参数学习，这种设计称为 *QK-norm*，我们将在 :numref:`sec_transformer-block` 中遇到它。

<!--en:a2344bb8-->
这种缩放消除了锐度对宽度 $d$ 的依赖，却未消除对键数 $m$ 的依赖。对于单位方差得分，熵约为 $\log m - \tfrac{1}{2}$，权重分布在约 $0.6\,m$ 个键上——无论上下文多长，总占固定比例。查找也会以同样方式被稀释：若匹配键领先其余每个键（共 $m - 1$ 个）的得分差为 $g$，则它分得的权重为 $1/(1 + (m-1)e^{-g})$。得分差 $g = 9$ 在 $1{,}000$ 个键中能拿到约 $0.9$ 的权重，在 $100{,}000$ 个键中却不足 $0.1$。为保持锐度，得分差必须随 $\log m$ 增长。因此，在某一上下文长度上训练的模型在更长上下文中注意力会更弥散，这也是某些模型随上下文长度增大得分尺度的原因（:numref:`sec_attention-further-reading`）。

<!--en:c4d98b0a-->
## 掩码

<!--en:919f31c0-->
两种常见条件会将特定查询–键对排除在注意力之外：

<!--en:41702b19-->
1. **填充**：将不等长序列用 `<blank>` 词元填充成小批量时，任何查询都不应关注填充位置。

<!--en:1ba4e8fa-->
2. **因果性**：在自回归语言建模中，位置 $t$ 的查询只能关注位置 $j \le t$ 的键。

<!--en:9e038af0-->
这两种约束均由布尔*掩码*张量表示：当允许查询 $i$ 关注键 $j$ 时为 `True`。

<!--en:f30dd2a1-->
### 掩码 Softmax 操作

<!--en:f87fde03-->
为了保持稠密张量形状，*掩码 softmax* 在调用 `softmax` 之前把被排除的得分（`~mask`）替换为大负数。填充值的选择需兼顾不同浮点格式：

<!--en:441091d6-->
* 硬编码常数如 $-10^6$ 在 float16 中会上溢（其最大有限幅值为 $65{,}504$）。

<!--en:dad43285-->
* 每当整行查询都被掩码时，字面 $-\infty$ 会产生 `NaN`，因为数值稳定的 softmax 会减去行最大值 $-\infty$，形成 $-\infty - (-\infty) = \mathrm{NaN}$。

<!--en:d0d9c4e6-->
* 采用张量数据类型的最小*有限*负值（`finfo(dtype).min`）可在 float16、bfloat16 与 float32 中将被排除的指数精确下溢为零而不产生 `NaN`。对于所有键都被掩码的查询行（`~mask.any(-1)`），`masked_softmax` 显式将所得权重置零。

<!--en:4991cabf-->
由于 `mask` 只需与 `X` 广播对齐，同一序列中所有查询共享的填充掩码可以按形状 `(batch, 1, keys)` 存储。

<!--en:774c6325-->
在包含两条长度为 $4$、有效长度分别为 $2$ 和 $3$ 的全零得分序列的小批量上，`masked_softmax` 将权重均匀分配在每行的有效前缀上：

<!--en:7e834401-->
### 因果掩码

<!--en:a39c5cd9-->
因果掩码仅允许查询 $i$ 关注满足 $j \le i$ 的键 $j$，构成下三角矩阵，排除了 $n^2$ 对中的 $n(n-1)/2$ 对（$n = 1{,}024$ 时为 $523{,}776$ 对）。当 `num_queries < num_keys` 时（例如带缓存生成期间），`causal_mask` 将查询与序列末尾位置对齐。

<!--en:d6d880d9-->
### 组合掩码

<!--en:bec7b2ad-->
当多项约束同时生效时，一对查询–键仅在每项约束都允许时才有效，因此布尔掩码在广播下通过逻辑与（`&`）组合（:numref:`fig_mask-algebra`）。

<!--en:cc20a6ce-->
![掩码通过逻辑与组合。对长度 6、有效长度 3 的序列，填充掩码只存一行键，广播为每个查询重复该行（浅色）；因果掩码为下三角；两者的逻辑与仅在二者皆允许时才放行。行为查询，列为键，实心格表示允许。](../img/mdl-attention-mask-algebra.svg)

<!--en:2eb80812-->
在等得分上将填充掩码（有效长度 $6$ 与 $3$）与因果掩码组合，第一条序列得到完整因果下三角，第二条序列的所有行都在键 $3$ 处截断：

<!--en:ae1132a4-->
在较短序列中，查询 $4$ 到 $6$ 本身是填充，但各自仍有有效键，因为因果三角总能回溯到键 $1$。这是掩码形状的性质，而非逻辑与的一般性质。若我们将填充掩码与*滑动窗口*（仅允许每个查询看到最近几个键）组合，窗口完全落入填充区的查询就会不剩任何有效键。单独无害的掩码组合后仍可能产生空行，而这正是 `masked_softmax` 显式置零的情形。

<!--en:8ad5fdf3-->
同一套布尔代数也适用于*打包序列*——将多篇短文档连结到同一行中以避免填充开销。把同文档指示矩阵 `doc[:, None] == doc[None, :]` 与 `causal_mask` 做逻辑与，即得块对角因果掩码：

<!--en:03ac08ca-->
## 小批量注意力

<!--en:041d0186-->
将 $n$ 个查询堆叠为 $\mathbf{Q} \in \mathbb{R}^{n \times d}$、$m$ 个键堆叠为 $\mathbf{K} \in \mathbb{R}^{m \times d}$、$m$ 个值堆叠为 $\mathbf{V} \in \mathbb{R}^{m \times d_v}$，即可用两次矩阵乘法与一次逐行 softmax 表示缩放点积注意力（:numref:`fig_attention-shapes`）：

<!--en:6e5479e4-->
![缩放点积注意力中的张量形状。$\mathbf{Q}\mathbf{K}^\top/\sqrt{d}$ 存有全部 $n \times m$ 个查询–键对的得分；经掩码与逐行 softmax 转化为权重 $\mathbf{A}$（此处带因果掩码，上三角留空）；再乘以 $\mathbf{V}$ 即得每个查询的值加权和。](../img/mdl-attention-shapes.svg)

<!--en:c9b7dd2c-->
对于带前导批量（及头）轴的小批量输入，批量矩阵乘法 `@` 作用于最后两维并自动广播前导轴。对 GPT-2 small 的单个头（$n = m = 1{,}024$，$d = d_v = 64$），得分矩阵包含 $1{,}048{,}576$ 个浮点数（fp32 下占 4 MiB），两次乘法耗费 $4n^2 d \approx 0.27$ GFLOPs——两者均随 $n$ 二次方增长。

<!--en:e41b5f81-->
### DotProductAttention 类

<!--en:639f1439-->
`DotProductAttention` 实现了 :eqref:`eq_softmax_QK_V`，支持可选掩码与注意力权重暂退（默认 $0.0$），并将最近一次的注意力权重保存在 `attention_weights` 中以便检查。

<!--en:e3a903ad-->
在 :numref:`subsec_attention-worked-example` 的向量上评估 `DotProductAttention`，精确复现了我们的手算结果：

<!--en:375cc14a-->
### 匹配两个单词的字母

<!--en:2cc0b42d-->
为了观察无投影的内容匹配能区分什么、不能区分什么，我们为 `"attention"` 与 `"translation"` 中的每个不同字母分配随机标准正态嵌入 $\mathbf{e} \in \mathbb{R}^{32}$，并让 `"attention"` 的字母去查询 `"translation"` 的字母。相同字母的期望缩放得分为 $\mathbb{E}[\|\mathbf{e}\|^2]/\sqrt{32} = \sqrt{32} \approx 5.7$，而不同字母的期望得分为 $0$、具有单位方差。

<!--en:a795a189-->
三种行为尤为突出：

<!--en:01396aaa-->
1. 唯一匹配（`i`、`o`）将几乎全部权重集中到对应字母上。

<!--en:0eab7449-->
2. 重复匹配（`a`、`t`、`n`）将权重均分到该字母在 `"translation"` 中的每一次出现上，因为纯内容键不含位置身份。

<!--en:4c759120-->
3. 未匹配查询（`e`）将概率质量分散到随机键上，因为即便没有相关键存在，softmax 权重之和也必须为一（在训练好的语言模型中，起始词元往往作为*注意力汇*吸收这些无处安放的质量，:cite:`Xiao.Tian.Chen.ea.2024`）。

<!--en:63642c6b-->
## 作为学得对齐的注意力

<!--en:c9e9ee37-->
可学习注意力发源于神经机器翻译 :cite:`Bahdanau.Cho.Bengio.2014`，旨在缓解序列到序列循环神经网络的定长向量瓶颈（:numref:`sec_seq2seq`）。每一步解码时，解码器查询全部编码器状态，学得的注意力权重会自发恢复源语言与目标语言之间的词对齐——整体呈单调对角线，并在词序不同处出现偏离对角线的交叉（例如英语“*black cat*”对比法语“*chat noir*”）。

<!--en:3c0d6ec8-->
我们可以在极简模型 `ToyAligner` 中观察对齐的涌现。源序列由从大小 $16$ 的词表中抽取的 $8$ 个词元构成，目标序列施加一个交换位置 $3$ 与 $4$ 的固定置换 $\pi$。每个输出位置 $j$ 持有一个学得的查询向量；每个源键是独热词元与独热源位置连结后的线性投影；值则是独热源词元。

<!--en:6c8b229e-->
我们通过最小化置换后目标词元的负对数似然，用 Adam 训练 `ToyAligner` 共 100 步。

<!--en:16659da1-->
在 $1{,}000$ 条测试序列上将未训练模型与三次独立训练运行对比，可见梯度下降可靠收敛至 $100\%$ 准确率，且在输出位置平均下把超过 $99\%$ 的权重落在 $\pi(j)$ 上：

<!--en:866a051d-->
在第一条测试序列上可视化训练前后的注意力权重矩阵，证实 `ToyAligner` 将无结构的初始分布转化为 $\pi$ 的精确置换矩阵（位置 $3$ 与 $4$ 处呈非对角交换）：

<!--en:4372bdd8-->
即便源序列中存在重复词元，训练后的注意力热力图依然精确恢复了 $\pi$ 的置换矩阵，因为键在词元身份之外同时编码了位置。不过在通用序列建模中，查询必须源自序列本身，单个位置可能需要同时检索多个不同的值（:numref:`sec_multihead-attention`），而位置编码也必须能泛化到不同序列长度（:numref:`sec_positional-information`）。

<!--en:30ac03ff-->
## 小结

<!--en:a38a4d0f-->
缩放点积打分 $a(\mathbf{q}, \mathbf{k}) = \mathbf{q}^\top \mathbf{k} / \sqrt{d}$ 舍去了高斯核的二次范数惩罚，用单次矩阵乘法 $\mathbf{Q}\mathbf{K}^\top$ 即可评估所有成对得分。除以 $\sqrt{d}$ 为单位方差输入保持单位得分方差，防止 softmax 随头宽度 $d$ 增大而饱和并导致得分梯度消失。序列填充与因果解码等结构约束通过布尔掩码施加并在逻辑与下组合，采用 `finfo(dtype).min` 配合显式空行置零以避免 `float16` 上溢与 `NaN` 传播。最后，纯内容键会在重复词元间均分注意力，而位置感知键则支持端到端学习序列对齐。

<!--en:2294243a-->
## 练习

<!--en:e148c7aa-->
1. **得分的不变性**。高斯得分 :eqref:`eq_gaussian-expansion` 与缩放点积 :eqref:`eq_dot_product_attention` 都通过 softmax :eqref:`eq_attn-scoring-alpha` 定义注意力权重。
    1. 针对这两种得分，分别判断以下哪些变换使权重保持不变：给每个键加上同一向量 $\mathbf{c}$；给查询与每个键同时加上 $\mathbf{c}$；将查询与每个键同乘一个正交矩阵。
    1. 查询与键通常由输入经仿射映射得到：$\mathbf{q} = \mathbf{W}_q \mathbf{x} + \mathbf{b}_q$，$\mathbf{k}_i = \mathbf{W}_k \mathbf{y}_i + \mathbf{b}_k$。将 $\mathbf{q}^\top \mathbf{k}_i$ 展开为四项，证明权重不依赖 $\mathbf{b}_k$。损失关于 $\mathbf{b}_k$ 的梯度是多少？
    1. $\mathbf{b}_q$ 通过四项中的哪一项影响权重？它能表达无偏置得分所不能表达的何种键偏好？

<!--en:32df9b25-->
1. [code] **Softmax 雅可比矩阵**。`jacobian_norm` 度量雅可比矩阵 :eqref:`eq_softmax-jacobian` 的 Frobenius 范数。
    1. 由 :eqref:`eq_attn-scoring-alpha` 推导 :eqref:`eq_softmax-jacobian`，证明对有限得分其零空间由全一向量张成，并在随机得分向量上用自动微分检验该公式。
    1. 计算权重均匀分布在 $m$ 个键中的 $k$ 个键上时的范数，找出使其最大化的 $k$，并通过采样随机权重向量确认无一超过该最大值。据此解释为何前文表格中未缩放范数从 $d = 4$ 升至 $d = 16$ 后又下降。
   :exlabel:`ex_attention-scoring-softmax-jacobian`

<!--en:d9a976bb-->
1. **全掩码行**。`masked_softmax` 用该数据类型的最小有限负值覆盖被排除得分，随后将没有有效键的查询行置零。
    1. 构造一行四个全被排除的得分。分别在 float16 中填入 $-10^6$、在 float32 中填入 $-\infty$ 以及在 float32 中填入 `finfo(dtype).min`，不经 `masked_softmax` 末尾的置零步骤而直接施加框架的 softmax。报告各自结果，并顺着减去行最大值的过程追踪成因。
    1. 在查询、键与值均来自同一序列的自注意力层中，设某个填充位置的查询没有有效键（正如 :numref:`subsec_composing-masks` 的复合掩码可能造成的那样），且被排除得分被覆盖为 $-\infty$，从而该位置输出为 NaN。即便该输出被丢弃，且下一层注意力中每个有效查询都排除了该填充位置作为键，解释为何该 NaN 仍会污染该序列下一层所有有效位置的输出。

<!--en:f8004b14-->
1. **复合掩码**。:numref:`subsec_composing-masks` 用逻辑与组合掩码，并提醒单独无害的掩码组合后可能使某些查询不剩有效键。宽度为 $w$ 的因果滑动窗口允许位置 $t$ 的查询关注位置 $t - w + 1, \ldots, t$ 的键。
    1. 对长度 $6$、有效长度 $3$ 的序列，将填充掩码与宽度 $2$ 的因果滑动窗口写成 $6 \times 6$ 布尔矩阵。验证两者各自都为每个查询保留至少一个键，并找出逻辑与之后行为空的查询。
    1. 证明只要每个掩码都允许每个查询关注自身位置，它们的逻辑与就不会出现空行。填充、因果、滑动窗口与打包序列掩码中哪些满足该条件？这如何解释你找到的空行？
    1. 某些实现会加上一个偏置矩阵（允许对为 $0$，排除对为 $c < 0$），并通过将偏置相加来组合掩码。取 $c$ 为单精度最小有限负值（约 $-3.4 \times 10^{38}$）。计算两个此类偏置在单精度下的和，并确定 softmax 在以下两类行上的返回值：所有键都被两个掩码同时排除的行，以及所有键都被排除但部分键仅被一个掩码排除的行。
   :exlabel:`ex_attention-scoring-composite-masks`

<!--en:ef81a0c6-->
1. **随机得分的熵**。● 前文缩放后的熵曲线停留在 $3.7$ 奈特附近，低于均匀值 $\log 64 \approx 4.16$。固定一个查询 $\mathbf{q} \in \mathbb{R}^d$，并如 `softmax_weights` 那样抽取 $m$ 个各坐标独立服从标准正态分布的键。
    1. 证明缩放得分 $a_i = \mathbf{q}^\top \mathbf{k}_i / \sqrt{d}$ 是均值 $0$、方差 $s^2 = \|\mathbf{q}\|^2 / d$ 的独立正态变量，并计算按 `softmax_weights` 抽取 $\mathbf{q}$ 时 $s^2$ 的期望值。
    1. 权重的熵为 $H = \log Z - \sum_i \alpha_i a_i$，其中 $Z = \sum_j \exp(a_j)$。对大 $m$，用期望值替换 $Z/m$ 与 $\sum_i \exp(a_i)\, a_i / m$，推导
       $$H \approx \log m - \frac{s^2}{2}.$$
       计算 $m = 64$、$s = 1$ 时的近似值。
    1. 该近似要求 $Z$ 集中在其均值附近。计算 $Z$ 的相对标准差关于 $s$ 与 $m$ 的表达式，并据此导出该近似成立的 $s^2$ 条件。未缩放得分满足 $s^2 = \|\mathbf{q}\|^2$，期望为 $d$。计算 $m = 64$ 在 $s^2 = 4$ 与 $s^2 = 8$ 处的相对标准差，并将近似值与前文绘制的 $d = 4$ 和 $d = 8$ 处的未缩放熵对比。
   :exlabel:`ex_attention-scoring-entropy-of-random-scores`

<!--en:3b849c69-->
1. [code] **零附近的加性得分**。● 加性得分 :eqref:`eq_additive-attn` 在 $\tanh$ 内部将投影后的查询与投影后的键相加。
    1. 将 $\tanh$ 替换为恒等映射，证明此时注意力权重不依赖查询。
    1. 在零附近将 $\tanh$ 展开至三阶，找出权重借以依赖查询的最低阶项，并说明当 $\mathbf{W}_q$ 与 $\mathbf{W}_k$ 同时乘以小因子 $\epsilon$ 时该依赖如何缩放。
    1. 为 $\mathbb{R}^8$ 中 $3$ 个查询与 $6$ 个键（元素独立服从标准正态分布）实现隐藏宽度 $r = 16$ 的加性得分，按标准正态除以输入宽度平方根初始化 $\mathbf{W}_q$、$\mathbf{W}_k$ 与 $\mathbf{w}_v$。将 $\mathbf{W}_q$ 与 $\mathbf{W}_k$ 乘以 $\epsilon \in \{1, 0.3, 0.1, 0.03\}$，测量三个查询权重行之间的最大差值（跨多次抽样取平均），检验你推导的缩放律。在哪些尺度下权重才显著依赖查询？
   :exlabel:`ex_attention-scoring-additive-near-zero`

<!--en:c83eee72-->
1. [code] **对齐变体**。● :numref:`subsec_learned-alignment` 中的 `ToyAligner` 依靠每个输出位置一个学得查询以及同时携带词元与位置的键来学习置换 $\pi$。
    1. 从键中移除独热位置，使其仅依赖词元。训练前预测输出位置 $j$ 是否仍能将权重落在 $\pi(j)$ 上，以及模型大致能达到多少准确率；随后训练并对比。将结果与 :numref:`subsec_cross-attention-alignment` 中的字母示例联系起来。
    1. 将得分替换为加性规则 :eqref:`eq_additive-attn`，比较两种模型达到 $99\%$ 准确率所需的步数。训练前，利用练习 :exref:`ex_attention-scoring-additive-near-zero` 预测加性模型在投影初始化较小时的起步表现，并加以检验。
    1. 令查询与键的宽度 $d \in \{16, 256, 1024\}$ 且采用标准正态初始化，分别在有无 $1/\sqrt{d}$ 因子下训练。将训练曲线与初始化时的权重熵联系起来。
    1. 证明 `ToyAligner` 无法学习依赖词元的重排，例如仅当首词元属于指定词表子集时才交换相邻两词元。（提示：其得分是所有位置共享的词元项加上位置项；比较相邻两者的得分。）说明查询或键需要依赖什么才能实现此类重排。

<!--en:647c3ed8-->
[讨论](https://d2l.discourse.group/t/36769)

<!--en:6eabebea-->
注意力打分函数、缩放点积与掩码<br>**点积对比加性打分 · 1/√d 方差缩放 · softmax 雅可比矩阵 · 布尔掩码代数 · 学得的对齐**

<!--en:12f3d0f5-->
::: {.slide title="可训练注意力层的两项要求"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:823659a1-->
- **1. 快速、可学习的打分（$n^2$ 对）**：读取 $n = 1{,}024$ 个词元的单个注意力头每层需评估 $1{,}024^2 = 1{,}048{,}576$ 个查询–键对；打分规则 $a(\mathbf{q}, \mathbf{k})$ 必须直接映射到稠密 GPU 矩阵乘法硬件。

<!--en:466d31de-->
- **2. 排除无效对（掩码）**：填充小批量包含 `<blank>` 词元，而因果语言模型必须屏蔽 $n(n-1)/2 = 523{,}776$ 个未来对，使位置 $t$ 无法偷看 $> t$ 的词元。

<!--en:3bb14460-->
::: {.slide title="从高斯距离到点积得分"}

<!--en:74227c94-->
[推导得分]{.kicker}

<!--en:a63b8a29-->
- **高斯距离展开**：
  $$-\frac{1}{2}\|\mathbf{q} - \mathbf{k}_i\|^2 = \mathbf{q}^\top \mathbf{k}_i - \frac{1}{2}\|\mathbf{k}_i\|^2 - \frac{1}{2}\|\mathbf{q}\|^2$$

<!--en:19f1b5e3-->
- **查询范数相消**：因 $-\frac{1}{2}\|\mathbf{q}\|^2$ 对所有键 $i$ 相同，softmax 的平移不变性会将其抵消。

<!--en:6c88bd63-->
- **键长充当先验**：舍去 $-\frac{1}{2}\|\mathbf{k}_i\|^2$ 得到 $a(\mathbf{q}, \mathbf{k}_i) = \mathbf{q}^\top \mathbf{k}_i$，使 $\|\mathbf{k}_i\|$ 成为乘法显著性先验。

<!--en:920268df-->
::: {.slide title="加性（MLP）对比点积打分"}

<!--en:5c3066c9-->
[硬件效率]{.kicker}

<!--en:aed405b2-->
- **加性注意力（Bahdanau 等，2014）**：$a_{\textrm{add}}(\mathbf{q}, \mathbf{k}) = \mathbf{w}_v^\top \tanh(\mathbf{W}_q \mathbf{q} + \mathbf{W}_k \mathbf{k})$ 需要物化三维 $(n, m, r)$ 中间激活张量。

<!--en:21b28dfd-->
- **小权重陷阱**：在 $0$ 附近 $\tanh(u) \approx u$ 近似线性，查询项 $\mathbf{W}_q\mathbf{q}$ 在 softmax 中跨键相消。

<!--en:1284c47d-->
- **缩放点积（$\mathbf{Q}\mathbf{K}^\top / \sqrt{d}$）**：单次 Tensor Core GEMM 即可算出全部 $n \times m$ 个得分，并在所有尺度上保持 $\mathbf{q}$ 与 $\mathbf{k}$ 的双线性耦合。

<!--en:be5ae169-->
::: {.slide title="为何未缩放点积按 √d 增长"}

<!--en:5b01b6a8-->
[方差校准]{.kicker}

<!--en:8cae2414-->
- **方差线性增长**：对独立单位方差坐标 $q_j, k_j$：
  $$\mathbb{E}[\mathbf{q}^\top \mathbf{k}] = 0, \qquad \textrm{Var}(\mathbf{q}^\top \mathbf{k}) = d$$

<!--en:744c09b4-->
- **离散度扩大**：未缩放点积标准差为 $\sqrt{d}$（$d = 64$ 时为 $8$；$d = 512$ 时为 $22.6$），将 softmax 推向饱和。

<!--en:665ea0f3-->
- **自动温度（$1/\sqrt{d}$）**：除以 $\sqrt{d}$ 在所有头宽度 $d$ 上恢复单位得分方差。

<!--en:a8c64602-->
::: {.slide title="实例演示：手算缩放点积"}

<!--en:525a8730-->
[分步追踪]{.kicker}

<!--en:219d3499-->
- **设定（$d = 4$，缩放因子 $1/\sqrt{4} = 1/2$）**：查询 $\mathbf{q}_1 = (2,2,0,0)$、$\mathbf{q}_2 = (0,0,2,0)$ 关注键 $\mathbf{k}_1 = (1,1,0,0)$、$\mathbf{k}_2 = (0,0,1,1)$、$\mathbf{k}_3 = (0,0,1,-1)$。

<!--en:085448f3-->
- **正交键仍获权重**：键 $\mathbf{k}_2, \mathbf{k}_3$ 与 $\mathbf{q}_1$ 的点积为 $0$，但 $e^0 = 1$ 使它们各获 $10.7\%$ 权重。

<!--en:d7a137ef-->
- **缩放的效果**：省略 $1/2$ 缩放因子会将 $\mathbf{q}_1$ 在 $\mathbf{k}_1$ 上的权重从 $0.787$ 锐化至 $0.965$。

<!--en:20344e8d-->
::: {.slide title="Softmax 饱和与 Softmax 雅可比矩阵"}

<!--en:1edfba85-->
[梯度动力学]{.kicker}

<!--en:8dd8a272-->
- **对称 Softmax 雅可比矩阵**：
  $$\frac{\partial \boldsymbol{\alpha}}{\partial \mathbf{a}} = \mathrm{diag}(\boldsymbol{\alpha}) - \boldsymbol{\alpha}\boldsymbol{\alpha}^\top$$

<!--en:2ec8c15e-->
- **独热顶点处消失**：当 $\boldsymbol{\alpha} \to \mathbf{e}_{i^*}$ 时，每个对角元素 $\alpha_i(1 - \alpha_i) \to 0$，每个非对角元素 $-\alpha_i \alpha_j \to 0$。

<!--en:bd314f0b-->
- **训练后果**：在饱和行中，反向传播的得分梯度 $\partial \mathcal{L} / \partial \mathbf{a}$ 消失，冻结未被选中的键。

<!--en:06d3586d-->
::: {.slide title="跨头宽度度量熵坍缩"}

<!--en:63718f6d-->
[实证验证]{.kicker}

<!--en:06c69923-->
- **实验设定**：$2{,}048$ 个标准正态查询在宽度 $d \in \{4, \ldots, 512\}$ 上关注 $m = 64$ 个标准正态键。

<!--en:0fcbacf4-->
- **缩放不变性**：加上 $1/\sqrt{d}$ 后，权重熵在全部宽度上平稳保持在 $\log 64 - \frac{1}{2} \approx 3.66$ 奈特附近（有效键池 $\approx 39$ 个键）。

<!--en:fd6ad26a-->
- **未缩放坍缩**：去掉 $1/\sqrt{d}$ 后，熵在 $d = 512$ 处骤降至 $\approx 0.2$ 奈特，尚未做一次梯度更新就已近乎独热。

<!--en:5f2ccfe6-->
::: {.slide title="最大权重与雅可比范数随维度 d 的变化"}

<!--en:2a7ab2ed-->
[定量诊断]{.kicker}

<!--en:7e57ca84-->
对比平均最大权重 $\max_i \alpha_i$ 与平均 Frobenius 范数 $\|\mathrm{diag}(\boldsymbol{\alpha}) - \boldsymbol{\alpha}\boldsymbol{\alpha}^\top\|_F$，印证 $1/\sqrt{d}$ 如何稳定梯度：

<!--en:1a0f193b-->
为何未缩放雅可比范数先从 $d = 4$（$\approx 0.26$）升至 $d = 16$（$\approx 0.29$）再下降？当权重在 $k = 2$ 个竞争键之间平分时，$\|\mathbf{J}\|_F$ 取得最大值（$\|\mathbf{J}\|_F = 1/2$），权重从均匀（$m = 64$）过渡到独热（$k = 1$）的过程中会短暂经过这一状态。

<!--en:393e1afa-->
::: {.slide title="序列模型为何需要布尔注意力掩码"}

<!--en:f9fefd89-->
[注意力掩码]{.kicker}

<!--en:1c74b1e4-->
稠密 GPU 矩阵乘法一次评估全部 $n \times m$ 个查询–键对，因此结构约束通过在 softmax 规范化前屏蔽禁止对来施加：

<!--en:fd603f17-->
- **1. 填充掩码（变长批量）**：当长度为 $2, 3, 4$ 的序列用 `<blank>` 词元填充以共享 `(batch, 4)` 张量时，任何查询都不应读取 `<blank>` 键。

<!--en:cd085010-->
- 广播形状 `(batch, 1, keys)` 将同一有效键前缀应用于序列中的每个查询。

<!--en:f26f02fa-->
- **2. 因果掩码（自回归解码）**：基于位置 $\le t$ 预测词元 $t + 1$ 时，查询 $i$ 仅可关注满足 $j \le i$ 的键 $j$。

<!--en:1386f54c-->
- 形状为 `(queries, keys)` 的下三角布尔矩阵排除了全部 $n(n-1)/2$ 个上三角未来对。

<!--en:9d84bd89-->
::: {.slide title="陷阱：为掩码 softmax 选取填充值"}

<!--en:15f6abbb-->
[浮点风险]{.kicker}

<!--en:8aa8c519-->
- **硬编码 `-1e6`**：在 `float16`（最大有限幅值 $65{,}504$）中发生上溢。

<!--en:c273622f-->
- **字面 `-inf`**：在任意全被掩码的行（`all False`）上，行最大值为 $-\infty$，减最大值得到 $-\infty - (-\infty) = \mathrm{NaN}$，污染下一层 GEMM 中的全部词元。

<!--en:8cc88e4e-->
- **`finfo(dtype).min` + 置零**：在 `float16`、`bfloat16` 与 `float32` 中将排除项指数安全下溢为 `0.0`，同时用 `where(mask.any(-1))` 干净地将空行置零。

<!--en:62edf891-->
::: {.slide title="实现安全的掩码 Softmax 与填充掩码"}

<!--en:ce0f4436-->
[实现]{.kicker}

<!--en:adab0fa1-->
`masked_softmax` 用 `finfo(X.dtype).min` 填充排除项，并显式将无有效键的查询行置零：

<!--en:cb017247-->
::: {.slide title="通过布尔代数（逻辑与）组合掩码"}

<!--en:89b6052d-->
[掩码组合]{.kicker}

<!--en:650106e1-->
- **合取规则**：当多项约束同时生效时，查询 $i$ 可关注键 $j$ 当且仅当*每项*约束均放行 $(i, j)$：
  $$\texttt{mask} = \texttt{padding\_mask} \;\mathbin{\&}\; \texttt{causal\_mask}$$

<!--en:d060c208-->
- **广播求交**：`(batch, 1, n)` 填充掩码与 `(n, n)` 因果掩码在 `&` 下干净地广播为 `(batch, n, n)`。

<!--en:aebfc18b-->
![填充掩码与因果掩码在广播下经逻辑与组合。](../img/mdl-attention-mask-algebra.svg){.nostretch width=100%}

<!--en:029f94bf-->
::: {.slide title="可视化填充与因果复合掩码"}

<!--en:3450d0fe-->
[掩码热力图]{.kicker}

<!--en:c9078cc3-->
- **填充 `&` 因果**：在全零得分上，第 $i$ 行对 $\min(i+1, \ell_{\textrm{valid}})$ 个键取平均，将第二条序列截断在键 $3$ 处。

<!--en:b8c656b8-->
::: {.slide title="可视化打包文档掩码"}

<!--en:3450d0fe-2-->
[掩码热力图]{.kicker}

<!--en:6c7e3f1b-->
- **文档打包**：将短文档 `doc = [0,0,0, 1,1, 2]` 拼入一行并计算 `(doc[:, None] == doc[None, :]) & causal_mask(6)`，生成零跨文档泄漏的块对角因果掩码。

<!--en:a2a0418b-->
::: {.slide title="作为两次矩阵乘法的小批量注意力"}

<!--en:a276c29b-->
[矩阵形式]{.kicker}

<!--en:497641d8-->
- 将 $n$ 个查询堆叠为 $\mathbf{Q} \in \mathbb{R}^{n \times d}$、$m$ 个键堆叠为 $\mathbf{K} \in \mathbb{R}^{m \times d}$、$m$ 个值堆叠为 $\mathbf{V} \in \mathbb{R}^{m \times d_v}$，两次 GEMM 即可完成全部 $n$ 次查找：
  $$\textrm{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \mathrm{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d}}\right)\mathbf{V} \in \mathbb{R}^{n \times d_v}$$

<!--en:7cbf99a2-->
- **GPT-2 Small 单头（$n=m=1{,}024, d=d_v=64$）**：得分矩阵含 $1{,}024^2 = 1{,}048{,}576$ 个浮点数（`float32` 下 $4\text{ MiB}$）；两次乘法耗费 $4n^2 d \approx 0.27\text{ GFLOPs}$。

<!--en:045d84f0-->
![小批量缩放点积注意力中的张量形状。](../img/mdl-attention-shapes.svg){.nostretch width=100%}

<!--en:1b29bfcf-->
::: {.slide title="DotProductAttention 模块"}

<!--en:f18ec381-->
[模块实现]{.kicker}

<!--en:b6700a0e-->
`DotProductAttention` 仅作用于最后两维，自动透传任意前导批量与头轴：

<!--en:724d1b22-->
::: {.slide title="用代码验证手算结果"}

<!--en:a7f9a231-->
[合理性检验]{.kicker}

<!--en:9f5cbd64-->
将前文实例中的两个 $4\text{D}$ 查询与三个 $4\text{D}$ 键传入 `DotProductAttention`，精确复现手算权重与输出：

<!--en:0713de01-->
在大规模训练之前，务必在具有已知闭式 softmax 输出的小输入上验证自定义注意力与掩码模块。

<!--en:f38af194-->
::: {.slide title="纯内容匹配能做到什么、做不到什么"}

<!--en:3e2f79c9-->
[纯内容查找]{.kicker}

<!--en:4ddfd593-->
- 为 `"attention"` 与 `"translation"` 中每个不同字母分配随机嵌入 $\mathbf{e} \in \mathbb{R}^{32}$（相同字母得分 $\approx \sqrt{32} \approx 5.7$；不同字母得分 $\approx 0 \pm 1$）：

<!--en:edecf18a-->
- **唯一匹配（`i`、`o`）**：将近 $100\%$ 权重集中于对应字母。

<!--en:6ca907e1-->
- **重复匹配（`a`、`t`、`n`）**：在所有副本间*均分*权重——纯内容无法区分位置。

<!--en:21bc5566-->
- **未匹配查询（`e`）**：被迫和为 $1$，将质量分散至随机键（这正是大语言模型中**注意力汇**的成因）。

<!--en:0c81e89e-->
::: {.slide title="端到端学习序列对齐"}

<!--en:70791179-->
[学得的对齐]{.kicker}

<!--en:830e82e7-->
梯度下降能否仅凭输出监督发现词序重排？在 `ToyAligner` 中，输出位置 $j$ 必须复制源词元 $\pi(j)$，其中 $\pi = (0, 1, 2, 4, 3, 5, 6, 7)$ 交换位置 $3$ 与 $4$：

<!--en:309f8fff-->
- **模型架构**：每个输出位置 $j$ 持有一个可训练查询 $\mathbf{q}_j \in \mathbb{R}^{16}$。

<!--en:4e94faa9-->
- **位置感知键**：源位置 $i$ 将其独热词元（$16\text{D}$）与独热位置（$8\text{D}$）连结后再乘以 $\mathbf{W}_k \in \mathbb{R}^{24 \times 16}$。

<!--en:8d3af678-->
- **值**：独热源词元，因此注意力输出直接给出预测的词元分布。

<!--en:4dc63da9-->
::: {.slide title="端到端学习序列对齐（续）"}

<!--en:70791179-2-->
[学得的对齐]{.kicker}

<!--en:19c8173f-->
`ToyAligner` 构造位置感知键，并由 `DotProductAttention` 读出独热值：

<!--en:4c9df242-->
::: {.slide title="ToyAligner 中置换矩阵的涌现"}

<!--en:cba18bb6-->
[训练结果]{.kicker}

<!--en:4317ee1a-->
- 在随机序列上以最小化负对数似然运行 $100$ 步 Adam 后，三次运行全部达到 $100\%$ 测试准确率，且平均将超过 $99\%$ 的权重落在 $\pi(j)$ 上：

<!--en:7ed93b49-->
- 即便源词元重复出现，学得的键投影仍能将每个查询干净地路由至 $\pi(j)$，表现为位置 $3$ 与 $4$（从 $0$ 计数）处的非对角交换。

<!--en:ee26445c-->
::: {.slide title="概念自测：缩放、掩码与不变性"}

<!--en:929b7671-->
[概念自测]{.kicker}

<!--en:5cdb4b26-->
检验你对缩放点积打分与布尔掩码的理解：

<!--en:8d24e785-->
1. **无缩放时的得分比**：在宽度 $d = 64$ 的头中，两个键的原始点积得分相差一个标准差（$\Delta = \sqrt{64} = 8$）。不加 $1/\sqrt{d}$ 与加上 $1/\sqrt{d}$ 时，它们的 softmax 权重之比分别是多少？

<!--en:fa4d3979-->
2. **仿射键偏置不变性**：设键由仿射层 $\mathbf{k}_i = \mathbf{W}_k \mathbf{y}_i + \mathbf{b}_k$ 生成。为何偏置向量 $\mathbf{b}_k$ 在点积注意力中的梯度恒为零（$\nabla_{\mathbf{b}_k} \mathcal{L} = \mathbf{0}$）？

<!--en:d823655e-->
3. **窗口 + 填充复合风险**：设序列 2 在填充后长度为 $6$ 的张量中有效长度为 $3$，我们施加 `padding_mask & sliding_window(w=2)`。查询位置 $i = 5$ 的掩码行会发生什么？

<!--en:557b98b6-->
**答案**：

<!--en:d8029ce2-->
1. **未缩放**：$e^8 \approx 2{,}981 : 1$。**按 $1/\sqrt{64} = 1/8$ 缩放**：$\Delta' = 1$，比值为 $e^1 \approx 2.72 : 1$。

<!--en:74402cec-->
2. 展开 $\mathbf{q}^\top(\mathbf{W}_k\mathbf{y}_i + \mathbf{b}_k) = \mathbf{q}^\top\mathbf{W}_k\mathbf{y}_i + \mathbf{q}^\top\mathbf{b}_k$ 可见 $\mathbf{q}^\top\mathbf{b}_k$ 与键索引 $i$ 无关，因此被 softmax 的平移不变性恒等抵消。

<!--en:2aa6f810-->
3. **第 $i = 5$ 行完全为空（`all False`）**。窗口允许键 $\{4, 5\}$，填充允许 $\{0, 1, 2\}$，两者交集为 $\emptyset$——这正是 `masked_softmax` 必须安全置零空行的原因。

<!--en:deddbddb-->
::: {.slide title="小结：注意力打分与掩码"}

<!--en:c5a222f8-->
[本节要点]{.kicker}

<!--en:0f5d90b3-->
- **缩放点积（$\mathbf{q}^\top\mathbf{k} / \sqrt{d}$）**：单次 GEMM（$2nmd$ 浮点运算）即可评估全部 $n \times m$ 对，同时保持 $\textrm{Var}(a) = 1$，防止 softmax 雅可比矩阵 $\mathrm{diag}(\boldsymbol{\alpha}) - \boldsymbol{\alpha}\boldsymbol{\alpha}^\top$ 消失。

<!--en:a9850760-->
- **加性打分**：通过 $\mathbf{w}_v^\top \tanh(\mathbf{W}_q\mathbf{q} + \mathbf{W}_k\mathbf{k})$ 处理 $d_q \neq d_k$，但付出 $O(nmr)$ 内存代价。

<!--en:e82be382-->
- **安全掩码代数**：以布尔 `&` 组合填充与因果掩码，并在 softmax 前填充被禁止的得分。
