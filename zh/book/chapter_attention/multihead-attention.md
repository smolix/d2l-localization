<!--en:400213f5-->
# 自注意力与多头注意力

<!--en:cc5898f1-->
在 :numref:`sec_attention-scoring-functions` 的示例中，查询来自一条序列，键与值来自另一条序列。仅解码器语言模型只有一条序列：为了给每个词元注入上下文，查询、键与值都必须从该序列自身派生。

<!--en:8d797dd7-->
考虑句子“*Alice gave Bob the book*”。理解 *gave* 需要识别施事者（*Alice*）、受事者（*Bob*）与宾语（*book*）。在*自注意力* :cite:`Cheng.Dong.Lapata.2016,Lin.Feng.Santos.ea.2017,Vaswani.Shazeer.Parmar.ea.2017` 中，每个词元都将自身表征投影为一个查询、一个键与一个值，使 *gave* 得以查询句中其余单词并聚合它们的值。

<!--en:1a0dcb62-->
然而，单次注意力查找对每个查询只生成*一个*概率分布，只返回单个混合向量。一个词元如何在不把多个不同论元塌缩成单一平均的前提下同时检索它们？我们首先在五词例句上追踪单头自注意力，接着证明一个信息论下界，阐明为何单头无法恢复两个独立值，最后构建*多头注意力*与*分组查询注意力*（GQA）。

<!--en:0c2e5121-->
## 自注意力

<!--en:3f14d969-->
在自注意力中，每个词元表征 $\mathbf{x}_i \in \mathbb{R}^d$（$\mathbf{X} \in \mathbb{R}^{n \times d}$ 的第 $i$ 行）通过学得的线性投影 $\mathbf{W}_q, \mathbf{W}_k \in \mathbb{R}^{d \times d_h}$ 与 $\mathbf{W}_v \in \mathbb{R}^{d \times d_v}$ 扮演三种不同角色：*查询* $\mathbf{x}_i\mathbf{W}_q$ 刻画词元寻找什么，*键* $\mathbf{x}_i\mathbf{W}_k$ 刻画它向其他查询提供什么，*值* $\mathbf{x}_i\mathbf{W}_v$ 刻画被选中时返回的内容。施加缩放点积注意力即得宽度为 $d_h$ 的单个注意力*头*：

<!--en:2f2a914f-->
### 单头作用于单句

<!--en:e3e04557-->
为了具体追踪 :eqref:`eq_self-attention`，将“*Alice gave Bob the book*”的每个单词表示为 9 维向量，连结 4 维独热语法角色（人、动作、物或功能词）与 5 维独热词身份。令 $\mathbf{W}_q$ 与 $\mathbf{W}_k$ 仅读取 4 维角色并映至 $d_h = 2$ 维，令 $\mathbf{W}_v$ 提取 5 维词指示向量：

<!--en:23607dad-->
| 角色 | 查询 | 键 |

<!--en:18adebdb-->
| 人（Alice、Bob） | $(1, -1)$ | $(1, 1)$ |

<!--en:1081ffe0-->
| 动作（*gave*） | $(1, 1)$ | $(1, -1)$ |

<!--en:e4a3936a-->
| 物（book） | $(1, -1)$ | $(1, 1)$ |

<!--en:d3658a0d-->
| 功能词（“the”） | $(0, 0)$ | $(0, 0)$ |

<!--en:a236f130-->
对 *gave* 而言，查询 $(1, 1)$ 与每个名词的键 $(1, 1)$ 点积为 $2$，与 *gave* 和“*the*”点积为 $0$。除以 $\sqrt{2}$ 后，每个名词得分 $1.41$，其余得分 $0$；softmax 将其转化为每个名词 $e^{1.41}/(3e^{1.41} + 2) \approx 0.29$、*gave* 与“*the*”各 $0.07$ 的权重（:numref:`fig_self-attention`）。

<!--en:53fe71d5-->
![单头自注意力作用于“Alice gave Bob the book”，采用上文代码手工设定的映射（$d_h = 2$）。每个词元发出一个查询、一个键与一个值。*gave* 的查询 $(1, 1)$ 通过 $\mathbf{q} \cdot \mathbf{k}/\sqrt{2}$ 与每个键打分；softmax 将得分 $1.41$ 与 $0$ 转为权重 $0.29$ 与 $0.07$；*gave* 的输出是各值的加权和，标示出这五个词。](../img/mdl-attention-self-attention.svg)

<!--en:a840f332-->
反之，每个名词的查询 $(1, -1)$ 在 *gave* 上得分 $1.41$（权重 $0.51$），其余处得分 $0$；而“*the*”的查询为零，均匀关注全部五个词（各 $0.20$）。施加因果掩码后，*gave* 被限制在 *Alice* 与自身，两者的得分 $(1.41, 0)$ 重新规范化为 $(0.80, 0.20)$。

<!--en:17631875-->
### 查询与键的独立映射

<!--en:2c869620-->
为何要使用独立的矩阵 $\mathbf{W}_q$ 与 $\mathbf{W}_k$？若单一投影 $\mathbf{u}_i = \mathbf{x}_i\mathbf{W}$ 同时充当查询与键，得分矩阵 $s_{ij} = \mathbf{u}_i^\top \mathbf{u}_j / \sqrt{d_h}$ 将是对称半正定的，由柯西–施瓦茨不等式满足 $s_{ij} \le \sqrt{s_{ii}\, s_{jj}} \le \max(s_{ii}, s_{jj})$。这将导致两件事不可能成立：由于 $s_{ij} = s_{ji}$，动词无法比名词寻找动词更强烈地寻找名词；而且两个词元永远无法彼此把对方打分排在自己之上——动词只有在名词范数更大时才能更偏好名词而非自身，而此时名词又会更偏好自身而非动词。独立的查询、键与值投影解耦了*谁在看*、*谁被找到*以及*传递何种内容*。

<!--en:99a0ff66-->
## 单头的局限

<!--en:07b351d6-->
在五词例句中，*gave* 把 *Alice*、*Bob* 与 *book* 混合成了单一加权平均。为了量化每个查询仅有一个注意力分布所带来的瓶颈，考虑*双复制任务*：两个源位置持有独立标准高斯值向量 $\mathbf{v}_1, \mathbf{v}_2 \in \mathbb{R}^{d_v}$ 以及固定的纯位置键，单个查询必须经由线性读出输出它们的连结 $\mathbf{t} = [\mathbf{v}_1; \mathbf{v}_2] \in \mathbb{R}^{2d_v}$。

<!--en:37b9ab15-->
由于键仅依赖位置，单头分配固定的 softmax 权重 $(\alpha_1, \alpha_2)$（$\alpha_1 + \alpha_2 = 1$），并向线性读出传入单一混合向量 $\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2 \in \mathbb{R}^{d_v}$。

<!--en:859946c7-->
**命题**：对于单个注意力头、两个固定纯位置键、独立标准高斯值 $\mathbf{v}_1, \mathbf{v}_2 \in \mathbb{R}^{d_v}$ 以及线性读出，无论 softmax 权重对 $(\alpha_1, \alpha_2)$ 如何取值，双复制任务上可达到的最小相对平方误差均为 $1/2$。

<!--en:ece735db-->
**证明**：给定 $\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2$，$\mathbf{v}_1$ 的最小均方误差估计量是条件期望 $\mathbb{E}[\mathbf{v}_1 \mid \mathbf{m}] = \tfrac{\alpha_1}{\alpha_1^2 + \alpha_2^2}\, \mathbf{m}$，它是 $\mathbf{m}$ 的线性函数，每个坐标留下的残差方差为 $1 - \tfrac{\alpha_1^2}{\alpha_1^2

<!--en:50fc153a-->
+ \alpha_2^2} = \tfrac{\alpha_2^2}{\alpha_1^2 + \alpha_2^2}$。由对称性，估计 $\mathbf{v}_2$ 在每个坐标留下的残差方差为 $\tfrac{\alpha_1^2}{\alpha_1^2 + \alpha_2^2}$。两者之和在每个坐标上为 $1$，占目标总方差 $2$ 的一半，因此无论 $(\alpha_1, \alpha_2)$ 为何，相对平方误差均为 $1/2$。$\blacksquare$

<!--en:f7b1f6f6-->
解决双复制任务需要两个要素：(1) 键上至少两组线性无关的*加权分布*；(2) 足以容纳全部 $2d_v$ 个检索坐标的*输出维度*（空间）（练习 :exref:`ex_multihead-what-the-bound-counts`）。下面验证单头的 $\sqrt{1/2} \approx 0.707$ 相对均方根误差下界，并展示具有不同权重的双头——哪怕是诸如 $(0.88, 0.12)$ 与 $(0.12, 0.88)$ 的软权重——也能让线性读出将 $2 \times 2$ 混合矩阵求逆至浮点精度（:numref:`fig_one-head-averages`）。

<!--en:2f2c9c93-->
![单查询一组权重对比两组权重。单头只用一组 softmax 权重服务双复制任务，输出将两个待求值混在一起；具有不同权重的双头提供两个混合向量，线性读出据此恢复两个值。](../img/mdl-attention-one-head-averages.svg)

<!--en:ebcc7705-->
## 多头注意力

<!--en:da5595ab-->
### 投影多头

<!--en:2d09fb9b-->
*多头注意力* :cite:`Vaswani.Shazeer.Parmar.ea.2017` 并行运行 $H$ 个独立的注意力头，每个头拥有各自的查询、键与值投影 $\mathbf{W}_i^{(q)}, \mathbf{W}_i^{(k)}, \mathbf{W}_i^{(v)} \in \mathbb{R}^{d \times d_h}$：

<!--en:212ce8a9-->
并在施加最终线性投影 $\mathbf{W}_o \in \mathbb{R}^{H d_h \times d}$ 之前连结它们的输出（:numref:`fig_multi-head-attention`）：

<!--en:498d5312-->
![多头注意力。每个头读取相同的查询、键与值，将其投影到各自的子空间并在其中计算注意力；各头输出随后连结，并经一次输出投影重新组合。](../img/mdl-attention-multi-head.svg)

<!--en:4a9bfc4f-->
### 参数量与浮点运算数

<!--en:60cddb2b-->
将头宽度设为 $d_h = d/H$ 可使所有头的总维度保持为 $H d_h = d$。并排堆叠起来，$H$ 个查询投影正好构成单个 $d \times d$ 矩阵，键、值与输出投影同样如此。将一次乘加计为 $2$ 次浮点运算，作用于 $n$ 个词元的多头自注意力层需要

<!--en:8eea6b05-->
对 GPT-2 small 的单层（$d = 768$，$n = 1{,}024$），投影耗费 $4.8$ GFLOPs，打分与值混合耗费 $3.2$ GFLOPs，参数量为 $2.4 \times 10^6$。值得注意的是，参数量与主阶浮点运算数均不依赖头数 $H$：将 $d$ 拆为 $H$ 个头使每个头的内积缩小 $1/H$，同时并行运行 $H$ 个头（只有 $O(Hn^2)$ 的 softmax 开销随 $H$ 增长）。反过来，$d_h$ 也不能任意小：在 $d_h = 1$ 时，标量得分 $q k_j$ 关于 $k_j$ 单调，查询只能聚焦到极值键上（练习 :exref:`ex_multihead-narrow-heads`）。实践中 $d_h \in \{64, 128\}$ 是标准配置。

<!--en:518a9550-->
### 与卷积及循环的对比

<!--en:87722c23-->
:numref:`fig_cnn-rnn-self-attention` 与 :numref:`tab_cnn-rnn-attn` 将一维卷积（:numref:`chap_cnn`）、循环（:numref:`sec_rnn`）与自注意力作为处理 $n$ 个宽度为 $d$ 的词元的序列到序列层进行对比。

<!--en:7facde17-->
![五个词元上的序列层连通性。高亮边显示输入如何在单层内抵达第三个输出：核大小 $k = 3$ 的卷积仅看到近邻，循环沿链条逐步传递信息，自注意力则直接连接所有位置。每幅图下方标出远距词元间的路径长度以及输出能否并行计算。](../img/mdl-attention-cnn-rnn-self-attention.svg)

<!--en:59403698-->
:将 $n$ 个维度为 $d$ 的词元映射为 $n$ 个维度为 $d$ 的词元的单层开销。

<!--en:83a8eff7-->
| 层类型 | 复杂度 | 顺序操作数 | 最大路径长度 |

<!--en:9e063211-->
| 卷积（核大小 $k$） | $O(knd^2)$ | $O(1)$ | $O(n/k)$ |

<!--en:dc1110ce-->
| 循环 | $O(nd^2)$ | $O(n)$ | $O(n)$ |

<!--en:30537b51-->
| 自注意力 | $O(nd^2+n^2d)$ | $O(1)$ | $O(1)$ |

<!--en:9dbc3cf4-->
自注意力将 $O(1)$ 顺序步数（完全训练并行）与任意词元对之间 $O(1)$ 的最大路径长度结合在一起，消除了 $O(n)$ 步的循环梯度链（:numref:`sec_bptt`）。其代价是二次方的 $4n^2 d$ 打分与混合项，当 $n > 2d$（GPT-2 small 上为 $n > 1{,}536$）时，该项将超过 $8nd^2$ 的投影开销。

<!--en:869d223f-->
### 实现

<!--en:a10417bb-->
在 `MultiHeadAttention` 中，单个线性层一次性算出全部 $H$ 个头的投影，`split_heads` 将 `(batch, length, H * d_h)` 重塑为 `(batch, H, length, d_h)`，使 `DotProductAttention` 能在一次批量操作中执行所有头（:numref:`fig_head-split`）。遵循现代 Transformer 惯例，投影默认不含加性偏置（`bias=False`）。参数 `num_kv_heads` 支持键值头共享（:numref:`subsec_kv-head-sharing`）。

<!--en:c0a58c1c-->
![作为单个投影切片的多头。$n$ 个词元的投影查询被切成 $H$ 个宽度为 $d_h = d/H$ 的列切片，成为独立的头轴；每个头各自执行注意力，随后各头输出重新并排连结再送入输出投影 $\mathbf{W}_o$。键与值以同样方式切分。](../img/mdl-attention-head-split.svg)

<!--en:fd005a61-->
两个重塑与转置辅助函数 `split_heads` 和 `merge_heads`（:numref:`fig_head-split`）在注意力前将末维 $H d_h$ 折叠进显式头轴 `(batch, num_heads, length, width)`，并在之后重新连结 $H$ 个头的输出：

<!--en:5e388f4e-->
### 在双复制任务上学习的头

<!--en:3f1d9e60-->
现在我们在双复制任务上测试宽度 $d = 16$ 的 `MultiHeadAttention`（$d_v = 8$，补零至宽度 $16$；键为 $\mathbf{e}_1, \mathbf{e}_2$，查询为 $\mathbf{e}_3$）。

<!--en:31a7ba14-->
在每个头数 $H \in \{1, 2, 4\}$（均共享相同的总宽度 $d = 16$ 与参数量 $1{,}024$）下训练两个种子，比较它们的相对重构误差以及每个头落在第一个值向量 $\mathbf{v}_1$ 上的注意力权重 $\alpha_1$：

<!--en:d114c806-->
所有配置均含 $4 \times 16^2 = 1{,}024$ 个参数。正如命题所预测，$H = 1$ 停滞在 $\sqrt{1/2} \approx 0.71$ 下界，而 $H \in \{2, 4\}$ 学得不同的头权重，将误差降至 $\sim 10^{-7}$。

<!--en:beca7c1b-->
### 共享键与值

<!--en:464dc5de-->
在自回归生成期间，过去的键与值会缓存在显存中，使每个新词元无需重算投影即可关注此前所有位置（:numref:`sec_kv-cache`）。*分组查询注意力*（GQA）:cite:`Ainslie.Lee-Thorp.Jong.ea.2023` 让每组 $H / H_\textrm{kv}$ 个查询头共享一个键值头，将该缓存缩小 $H / H_\textrm{kv}$ 倍；令 $H_\textrm{kv} = 1$ 即得*多查询注意力*（MQA）:cite:`Shazeer.2019`。

<!--en:bd0eb6e6-->
在双复制任务上，共享值头对每个值至多张成 $H_\textrm{kv} d_h$ 个坐标，因此恢复 $d_v$ 维值需要 $H_\textrm{kv} d_h \ge d_v$（练习 :exref:`ex_multihead-sharing-keys-and-values`）。在 $d = 16$、$d_v = 8$ 下，布局 $(H, H_\textrm{kv}) = (2, 1)$ 与 $(4, 2)$ 满足 $H_\textrm{kv} d_h = 8$，可将任务求解至 fp32 精度；而 $(4, 1)$ 的 $H_\textrm{kv} d_h = 4$，尽管四个查询头学得了不同权重，仍退回到 $0.71$ 瓶颈：

<!--en:b43e5cd7-->
## 交叉注意力

<!--en:55b15d40-->
自注意力将同一序列 $\mathbf{X}$ 作为查询、键与值传入（`attention(X, X, X)`），而*交叉注意力*从目标序列 $\mathbf{A}$ 取查询、从源序列 $\mathbf{B}$ 取键与值（`attention(A, B, B)`），为 $\mathbf{A}$ 的每个词元产生一行输出。编码器–解码器 Transformer 在翻译时用交叉注意力读取编码后的源句，多模态模型则用它让文本词元查询视觉特征 :cite:`alayrac2022flamingo`。

<!--en:69f61a19-->
然而，即便引入多头，自注意力对词序依然视而不见：将“*Alice gave Bob the book*”中的 *Alice* 与 *Bob* 互换，*gave* 处的输出纹丝不动。注入序列顺序正是 :numref:`sec_positional-information` 的主题。

<!--en:30ac03ff-->
## 小结

<!--en:656c96ac-->
自注意力将序列中的每个词元投影为查询、键与值，以 $O(1)$ 顺序步数、$O(1)$ 路径长度和 $O(nd^2 + n^2d)$ 浮点运算连接所有位置对。由于单头对每个查询只形成值的一个凸混合，在同时检索两个独立值的任务上，任何单头的相对平方误差都至少为 $1/2$。多头注意力通过并行运行 $H$ 个宽度 $d_h = d/H$ 的子空间头并经 $\mathbf{W}_o$ 组合其输出突破了这一瓶颈，耗费与 $H$ 无关的 $4d^2$ 参数与 $8nd^2 + 4n^2d$ 浮点运算。分组查询注意力与多查询注意力在查询组间共享 $H_\textrm{kv} < H$ 个键值头，将生成缓存缩小 $H/H_\textrm{kv}$ 倍，只要共享值宽度 $H_\textrm{kv} d_h$ 足以容纳待检索特征即可保持检索能力。

<!--en:2294243a-->
## 练习

<!--en:f62bba76-->
1. [code] **窄头**。当 $d_h = d/H$ 时，:eqref:`eq_multihead-flops` 中的主阶计数不依赖 $H$，因此头数似乎可以一直免费增加到 $H = d$。考虑单个无掩码头，其在键 $\mathbf{k}_1, \ldots, \mathbf{k}_m \in \mathbb{R}^{d_h}$ 上的得分为 $\mathbf{q}^\top \mathbf{k}_j / \sqrt{d_h}$。若将查询乘以趋于无穷的因子时其权重集中到 $\mathbf{k}_j$ 上，则称该查询在键 $j$ 上锐利。
    1. 对 $d_h = 1$ 与互异标量键，证明每个查询的权重均关于 $k_j$ 单调。由此推出，此类头的查询只能在最大或最小的键上锐利。
    1. 证明当 $d_h = 2$ 时，总可以选取键与查询，使 $n$ 个查询中的每一个都各自在任意指定的一个键上锐利（对查询到键的任意指派均成立）。
    1. 结合这两项结果，说明当 $H$ 逼近 $d$ 时，注意力层放弃了哪些注意力模式。
    1. 在 $8$ 条序列的小批量上，对暂退率为 0、$d = 256$、$n = 512$ 的 `MultiHeadAttention` 自注意力前向传播就 $H \in \{1, 2, 4, 8, 16, 32, 64\}$ 计时。先执行一次预热调用，并在停止计时前等待结果就绪。报告最慢与最快配置之比，指出 :eqref:`eq_multihead-flops` 遗漏且随 $H$ 增长的开销，并检验它是否解释了所测趋势。
   :exlabel:`ex_multihead-narrow-heads`

<!--en:2bd25bf1-->
1. [code] **作为切片的多头**。`MultiHeadAttention` 为查询、键与值各计算一次宽度 $d$ 的投影，再用 `split_heads` 将其切分为多个头。
    1. 头 $i$ 拥有 `W_q`、`W_k` 与 `W_v` 输出特征的一个切片。确定 `W_o` 的哪些输入特征接收该头的输出。编写一个遍历各头、施加切片投影并逐头调用 `d2l.DotProductAttention` 的前向传播。在带填充掩码的随机输入上验证其与暂退率为 0 的 `MultiHeadAttention` 一致，并将循环扩展至 `num_kv_heads < num_heads`。
    1. 将 `split_heads` 的函数体替换为 `X.reshape(X.shape[0], num_heads, X.shape[1], -1)`，它返回相同形状的张量。描述每个“头”此时存有哪些数，在随机输入上展示输出已改变，并解释为何形状检查抓不到这一错误。若存在，哪些输入长度与宽度会使两个版本一致？

<!--en:88289fc0-->
1. **置换源序列**。在交叉注意力中，查询来自 $\mathbf{A} \in \mathbb{R}^{n \times d}$，键与值来自 $\mathbf{B} \in \mathbb{R}^{m \times d}$，两者均不含位置信息。设 $\boldsymbol{\Pi}$ 为 $m \times m$ 置换矩阵。
    1. 证明在不施加掩码时，将键与值参数中的 $\mathbf{B}$ 同时替换为 $\boldsymbol{\Pi}\mathbf{B}$ 不改变 `MultiHeadAttention` 的输出，而仅替换键参数一般会改变输出。
    1. 现在设填充掩码仅将 $\mathbf{B}$ 的前 $\ell$ 行标为有效。当掩码保持固定时，哪些置换不会改变输出？
   :exlabel:`ex_multihead-permuting-the-source`

<!--en:eb00465c-->
1. [code] **近乎相同的头**。● 权重为 $(0.5 + \epsilon, 0.5 - \epsilon)$ 与 $(0.5 - \epsilon, 0.5 + \epsilon)$ 的两个头提供两组不同混合，因此对任意 $\epsilon > 0$ 线性读出都能精确求逆。
    1. 写出该 $2 \times 2$ 混合矩阵，计算其特征值与特征向量，并将其条件数表示为 $\epsilon$ 的函数。
    1. 向两个混合向量加入标准差 $\sigma = 0.01$ 的独立高斯噪声，在 $\epsilon \in \{0.4, 0.1, 0.03, 0.01, 0.003, 0.001\}$ 上用 `readout_error` 测量误差。在双对数坐标上绘制误差随 $\epsilon$ 的变化，读出直线段的斜率，并用 (a) 中的条件数加以解释。
    1. 刚初始化的层中每个头对双复制任务两个位置的权重都接近 $(0.5, 0.5)$。修改 `train_copy_both` 以每 20 步记录一次相对误差与各头权重，并绘制 $H = 2$ 的两条曲线。借助混合矩阵的条件数解释前几百步误差曲线的形状。对 $H = 8$ 重复实验，将最终各头归类为近乎独热、软但互异以及近乎重复另一头三类。
   :exlabel:`ex_multihead-nearly-identical-heads`

<!--en:9c826093-->
1. **下界究竟在数什么**。● :numref:`subsec_one-mixture-bottleneck` 的命题固定了 softmax 权重，但其误差下界依赖的事实更弱：读出仅接收单个向量 $\mathbf{m} \in \mathbb{R}^{d_v}$，却要生成目标 $\mathbf{t} \in \mathbb{R}^{2d_v}$。
    1. 设 $\mathbf{m} \in \mathbb{R}^{d_v}$ 是 $\mathbf{v}_1$ 与 $\mathbf{v}_2$ 的任意函数（包括权重依赖值的混合），$\mathbf{W}_o \in \mathbb{R}^{d_v \times 2d_v}$ 为任意矩阵。证明
       $$\mathbb{E}\,\|\mathbf{m}\mathbf{W}_o - \mathbf{t}\|^2 \geq \tfrac{1}{2}\, \mathbb{E}\,\|\mathbf{t}\|^2.$$
       由此得出结论：只要读出是线性的且仅接收 $d_v$ 个数，内容相关的键、更多层或残差连接都无法突破该下界。
    1. 宽度为 $d$、含两个宽度 $d_h = d/2$ 的头的层接收补零至宽度 $d$ 的值 $\mathbf{v}_1, \mathbf{v}_2 \in \mathbb{R}^{d/2}$。给出能精确求解该任务的各头注意力权重、值投影 $\mathbf{W}_i^{(v)}$ 与输出投影 $\mathbf{W}_o$，并将你的权重与 :numref:`subsec_copy-both-learned` 中打印的结果对比。
    1. 将该命题推广到 $k$ 个源位置，持独立标准高斯值 $\mathbf{v}_1, \ldots, \mathbf{v}_k \in \mathbb{R}^{d_v}$，目标为 $[\mathbf{v}_1; \ldots; \mathbf{v}_k]$。$H$ 个头各自对值施加固定权重，头 $i$ 的权重构成矩阵 $\mathbf{A} \in \mathbb{R}^{H \times k}$ 的第 $i$ 行，线性读出接收全部 $H$ 个混合向量。证明最优相对平方误差为
       $$1 - \frac{\operatorname{rank}(\mathbf{A})}{k},$$
       且元素全正的 softmax 权重能够达到 $\operatorname{rank}(\mathbf{A}) = \min(H, k)$。
   :exlabel:`ex_multihead-what-the-bound-counts`

<!--en:a3a272ee-->
1. [code] **双复制任务上的键值共享**。● 设宽度为 $d$ 的层有 $H$ 个宽度 $d_h = d/H$ 的查询头与 $H_\textrm{kv} < H$ 个键值头。
    1. 利用练习 :exref:`ex_multihead-what-the-bound-counts` 中的计数论证证明：该层能求解任务当且仅当 $H_\textrm{kv} d_h \ge d_v$，且该条件充分。
    1. 用 `train_copy_both(2, 1)` 训练一个两个查询头共享单个键值头的层。找出两个头之间不同与共享的参数，并结合双复制任务解释为何差异必然出现在你找到的位置。
   :exlabel:`ex_multihead-sharing-keys-and-values`

<!--en:8c0660d6-->
[讨论](https://d2l.discourse.group/t/36770)

<!--en:fb0a1644-->
自注意力、多头注意力与键值共享<br>**自注意力 · 单头混合瓶颈 · 并行子空间多头 · 浮点运算与参数计数 · GQA 与 MQA**

<!--en:629dbed1-->
::: {.slide title="为何一条序列必须以多种方式查询自身"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:913159b7-->
- **多个句法论元**：在“*Alice gave Bob the book*”中，理解动词 *gave* 需要同时识别施事者（*Alice*）、受事者（*Bob*）与宾语（*book*）。

<!--en:b1a1ec0c-->
- **单头瓶颈**：单个注意力头对每个查询仅计算*一个*概率分布并返回单个混合向量（GPT-2 small 中为 $64$ 个浮点数），把所有被关注的论元平均在一起。

<!--en:289c384d-->
- **并行子空间多头**：并行运行 $H$ 路独立查找，使词元能够同时检索多个不同的论元。

<!--en:23178c32-->
::: {.slide title="自注意力：每个词元的三种学得投影"}

<!--en:bbfaf4b0-->
[自注意力形式]{.kicker}

<!--en:860561a9-->
- **同一输入 $\mathbf{X} \in \mathbb{R}^{n \times d}$ 的三种不同角色**：
  $$\textrm{SelfAttention}(\mathbf{X}) = \mathrm{softmax}\!\left(\frac{(\mathbf{X}\mathbf{W}_q)(\mathbf{X}\mathbf{W}_k)^\top}{\sqrt{d_h}}\right)\mathbf{X}\mathbf{W}_v$$

<!--en:99dc0daf-->
- **查询（$\mathbf{q}_i = \mathbf{x}_i \mathbf{W}_q$）**：位置 $i$ 所寻找的上下文特征。

<!--en:1ea92cb9-->
- **键（$\mathbf{k}_j = \mathbf{x}_j \mathbf{W}_k$）与值（$\mathbf{v}_j = \mathbf{x}_j \mathbf{W}_v$）**：位置 $j$ 对外宣告的特征，以及被选中时返回的内容向量。

<!--en:8852c9e9-->
::: {.slide title="为何查询与键需要独立矩阵"}

<!--en:ecf8bbbc-->
[查找的非对称性]{.kicker}

<!--en:75e169c3-->
- **对称半正定陷阱（$\mathbf{W}_q = \mathbf{W}_k = \mathbf{W}$）**：令 $\mathbf{u}_i = \mathbf{x}_i \mathbf{W}$ 会使得分矩阵 $s_{ij} = \mathbf{u}_i^\top \mathbf{u}_j / \sqrt{d_h}$ 对称且半正定。

<!--en:cd99b9cb-->
- **柯西–施瓦茨自亲和上界**：
  $$s_{ij} \le \sqrt{s_{ii}\,s_{jj}}$$

<!--en:2cc5405c-->
- **语言学失效模式**：得分对称（$s_{ij} = s_{ji}$），且由 $s_{ij} \le \max(s_{ii}, s_{jj})$，动词与名词永远无法*各自*更偏好对方而非自身。独立 $\mathbf{W}_q \neq \mathbf{W}_k$ 消除了这两项限制。

<!--en:28f93a01-->
::: {.slide title="实例演示：单头作用于五词例句"}

<!--en:97c38671-->
[追踪自注意力]{.kicker}

<!--en:02917136-->
将“*Alice gave Bob the book*”的每个词表示为连结 $4\text{D}$ 独热语法角色与 $5\text{D}$ 独热词指示向量的 $9\text{D}$ 向量，头宽度 $d_h = 2$：

<!--en:861bbde8-->
| 词元 | 语法角色 | 查询 $\mathbf{x}_i\mathbf{W}_q$ | 键 $\mathbf{x}_i\mathbf{W}_k$ |

<!--en:8f58c532-->
| *Alice, Bob* | 人 | $(1, -1)$ | $(1, 1)$ |

<!--en:a78be9d0-->
| *gave* | 动作（动词） | $(1, 1)$ | $(1, -1)$ |

<!--en:a27ce4fd-->
| *book* | 物 | $(1, -1)$ | $(1, 1)$ |

<!--en:cbe2064b-->
| *the* | 功能词 | $(0, 0)$ | $(0, 0)$ |

<!--en:f527de4c-->
- **为 *gave* 打分**：其查询 $(1, 1)$ 与每个名词键 $(1, 1)$ 点积为 $2$，与 *gave* 和 *the* 点积为 $0$。

<!--en:3b0018f6-->
- **缩放与 Softmax**：除以 $\sqrt{2}$ 后三个名词得分 $1.41$、其余为 $0$，权重为每个名词 $e^{1.41}/(3e^{1.41}+2) \approx \mathbf{0.29}$，*gave* 与 *the* 各 $\mathbf{0.07}$。

<!--en:ea20b190-->
::: {.slide title="可视化“Alice gave Bob the book”上的单头自注意力"}

<!--en:064c597f-->
[几何与因果掩码]{.kicker}

<!--en:aba99a9a-->
![单头自注意力将“gave”与全部五个词打分。](../img/mdl-attention-self-attention.svg){.nostretch width=90%}

<!--en:e9abe0bc-->
::: {.slide title="计算“Alice gave Bob the book”上的单头自注意力"}

<!--en:064c597f-2-->
[几何与因果掩码]{.kicker}

<!--en:92f06108-->
::: {.slide title="单头瓶颈：双复制任务"}

<!--en:b8e68af2-->
[信息论下界]{.kicker}

<!--en:cb15d985-->
在例句中，*gave* 收到等权混合 $0.29\,\mathbf{v}_{\textrm{Alice}} + 0.29\,\mathbf{v}_{\textrm{Bob}} + 0.29\,\mathbf{v}_{\textrm{book}}$。为了量化单头为何无法解耦多个论元，定义**双复制任务**：

<!--en:bb10351d-->
- **设定**：两个源位置持有独立高斯值 $\mathbf{v}_1, \mathbf{v}_2 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{d_v})$ 与固定纯位置键；单个查询必须通过线性读出输出 $\mathbf{t} = [\mathbf{v}_1; \mathbf{v}_2] \in \mathbb{R}^{2d_v}$。

<!--en:141693ee-->
- **单混合瓶颈**：因键固定，单头分配固定权重 $(\alpha_1, \alpha_2)$，只向读出递交*一个* $d_v$ 维向量 $\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2$。

<!--en:3cb86014-->
![单头只产生单一混合向量；双头提供两个独立混合向量。](../img/mdl-attention-one-head-averages.svg){.nostretch width=100%}

<!--en:71066c75-->
::: {.slide title="定理：任意单头都会损失一半方差"}

<!--en:4967cfe6-->
[下界证明]{.kicker}

<!--en:48151b9e-->
- **最优贝叶斯估计量**：给定 $\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2$，$\mathbf{v}_1$ 的最小均方误差估计为 $\mathbb{E}[\mathbf{v}_1 \mid \mathbf{m}] = \frac{\alpha_1}{\alpha_1^2 + \alpha_2^2}\,\mathbf{m}$，留下残差方差 $\frac{\alpha_2^2}{\alpha_1^2 + \alpha_2^2}$。

<!--en:878adbad-->
- **误差守恒**：估计 $\mathbf{v}_2$ 留下残差方差 $\frac{\alpha_1^2}{\alpha_1^2 + \alpha_2^2}$；两者之和在目标方差 $2$ 中占 $1$，对*任意* $(\alpha_1, \alpha_2)$ 给出相对均方误差 **$1/2$**（均方根误差 $\sqrt{1/2} \approx 0.707$）。

<!--en:1c8e1201-->
- **双头精确求逆**：两组不同权重构成可逆的 $2 \times 2$ 混合矩阵。

<!--en:6d32d664-->
::: {.slide title="双头将混合矩阵求逆至机器精度"}

<!--en:63718f6d-->
[实证验证]{.kicker}

<!--en:4b35ed12-->
具有不同权重的双头（哪怕是 $(0.88, 0.12)$ 与 $(0.12, 0.88)$ 这类软权重）提供两个线性无关的混合向量 $[\mathbf{m}_1; \mathbf{m}_2] \in \mathbb{R}^{2d_v}$，线性读出可将其求逆至 `float32` 精度：

<!--en:867609d4-->
恢复 $k$ 个独立的 $d_v$ 维值同时需要两项资源：(1) **至少 $k$ 组线性无关的注意力权重**（$\operatorname{rank}(\mathbf{A}) = k$）；(2) **至少 $k\,d_v$ 个总输出坐标**（空间）。

<!--en:35d1c339-->
::: {.slide title="多头注意力：并行子空间查找"}

<!--en:63cf87bb-->
[多头架构]{.kicker}

<!--en:72ec7b7c-->
- **子空间投影（$i = 1, \ldots, H$）**：每个头 $i$ 通过 $\mathbf{W}_i^{(q)}, \mathbf{W}_i^{(k)}, \mathbf{W}_i^{(v)} \in \mathbb{R}^{d \times d_h}$ 将 $\mathbf{X} \in \mathbb{R}^{n \times d}$ 投影至宽度 $d_h = d/H$：
  $$\mathbf{Z}_i = \mathrm{softmax}\!\left(\frac{(\mathbf{X}\mathbf{W}_i^{(q)})(\mathbf{X}\mathbf{W}_i^{(k)})^\top}{\sqrt{d_h}}\right)\mathbf{X}\mathbf{W}_i^{(v)}$$

<!--en:f5f4b316-->
- **连结与输出投影**：将全部 $H$ 个头的输出连结为 $n \times H d_h$，再用 $\mathbf{W}_o \in \mathbb{R}^{H d_h \times d}$ 跨头混合：
  $$\textrm{MHA}(\mathbf{X}) = [\mathbf{Z}_1, \ldots, \mathbf{Z}_H]\,\mathbf{W}_o \in \mathbb{R}^{n \times d}$$

<!--en:097d2bc0-->
![多头注意力并行执行 H 路子空间查找并投影连结后的输出。](../img/mdl-attention-multi-head.svg){.nostretch width=100%}

<!--en:2ae790b2-->
::: {.slide title="参数量与浮点运算数均与 H 无关"}

<!--en:0b56ca18-->
[计算复杂度]{.kicker}

<!--en:f70d4a42-->
- **主阶复杂度（$d_h = d / H$）**：
  $$\textrm{Params} = 4d^2, \qquad \textrm{FLOPs} = 8nd^2 + 4n^2 d$$

<!--en:652f4034-->
- **GPT-2 Small 单层（$d = 768, n = 1{,}024$）**：$2.36\text{M}$ 参数，投影耗费 $4.83\text{ GFLOPs}$，打分与值混合耗费 $3.22\text{ GFLOPs}$——无论 $H = 1$ 还是 $H = 12$ 完全相同。

<!--en:b6e0d5c7-->
- **为何不取 $H = d$（$d_h = 1$）**？在 $d_h = 1$ 时，标量得分 $q_i k_j$ 关于 $k_j$ 单调，查询只能聚焦到极值键上。

<!--en:08ed6180-->
::: {.slide title="对比卷积、循环与注意力"}

<!--en:4bd45711-->
[序列层分类]{.kicker}

<!--en:3ab708a0-->
| 层类型 | 浮点运算复杂度 | 顺序步数 | 最大路径长度 |

<!--en:425f27f4-->
| **一维卷积（核大小 $k$）** | $O(knd^2)$ | $O(1)$ | $O(n/k)$ |

<!--en:638c75be-->
| **循环（RNN）** | $O(nd^2)$ | $O(n)$ | $O(n)$ |

<!--en:93ee534e-->
| **自注意力** | $O(nd^2 + n^2d)$ | **$O(1)$** | **$O(1)$** |

<!--en:5aed5527-->
- 自注意力同时实现 $O(1)$ 并行训练深度与 $O(1)$ 词元间直接路径长度；其 $4n^2d$ 项仅在 $n > 2d$ 时才超过 $8nd^2$。

<!--en:370a67c4-->
![卷积、循环与自注意力的连通性、路径长度与并行度。](../img/mdl-attention-cnn-rnn-self-attention.svg){.nostretch width=100%}

<!--en:fa2722e1-->
::: {.slide title="通过张量重塑与转置向量化多头"}

<!--en:db66b284-->
[批量头轴]{.kicker}

<!--en:ddaf6310-->
- 我们不在 Python 循环中发起 $H$ 次独立矩阵乘法，而是一次性将所有头投影到 `(batch, n, H * d_h)`。

<!--en:55afb9a1-->
- **`split_heads`**：将特征轴重塑为 `(batch, n, H, d_h)` 并交换轴 `1` 与 `2` 得到 `(batch, H, n, d_h)`，使 `H` 充当批量维度。

<!--en:334952a6-->
- **`merge_heads`**：将轴 `1` 与 `2` 换回并在送入 $\mathbf{W}_o$ 前把 `(H, d_h)` 展平为 `H * d_h`。

<!--en:6af436e6-->
![将投影后的 (n, d) 张量切分为 H 个宽度 d_h = d/H 的头。](../img/mdl-attention-head-split.svg){.nostretch width=100%}

<!--en:ce33121d-->
::: {.slide title="实现 MultiHeadAttention"}

<!--en:f18ec381-->
[模块实现]{.kicker}

<!--en:ca0b4701-->
单个模块同时覆盖多头（`num_kv_heads = num_heads`）与分组查询注意力（`num_kv_heads < num_heads`）。构造函数按 `num_kv_heads` 确定键与值投影的尺寸：

<!--en:df85fa8b-->
::: {.slide title="实现 MultiHeadAttention（续）"}

<!--en:f18ec381-2-->
[模块实现]{.kicker}

<!--en:03e5b86b-->
前向传播切分多头，将每个键值头沿其查询组重复，随后执行注意力：

<!--en:9c538dbd-->
::: {.slide title="陷阱：直接重塑为 (B, H, n, d_h)"}

<!--en:8d193ffc-->
[隐蔽张量缺陷]{.kicker}

<!--en:9095a8ae-->
- **正确做法（先重塑，再交换轴 1 与轴 2）**：将每个词元的 $d$ 维向量切分为 $H$ 块宽度为 $d_h$ 的切片。

<!--en:97d83595-->
- **错误做法（`X.reshape(B, H, n, d_h)`）**：由于内存沿序列轴 $n$ 按行优先排列，直接重塑会把前 $n/H$ 个*词元*打包进“头 0”。

<!--en:8c07284f-->
- **隐蔽的形状一致**：两者均返回 `(B, H, n, d_h)`，因此任何形状检查都抓不到这一错误。

<!--en:cd3e01aa-->
::: {.slide title="双复制任务上的训练多头层"}

<!--en:63718f6d-2-->
[实证验证]{.kicker}

<!--en:34c1f832-->
我们在双复制任务上以 $2{,}000$ 步 Adam 训练 `MultiHeadAttention`（$d = 16$，值 $d_v = 8$ 补零至 $16$，所有模型均含 $4 \times 16^2 = 1{,}024$ 个参数）：

<!--en:b7a9f3b2-->
- **$H = 1$ 头**：停滞在相对误差 $0.71 \approx \sqrt{1/2}$，注意力权重停在 $(0.50, 0.50)$ 附近，与定理吻合。

<!--en:c5aa7129-->
- **$H \in \{2, 4\}$ 头**：自动分工（一个头把 $> 0.80$ 权重放在 $\mathbf{v}_1$ 上，另一个把 $< 0.20$ 放在 $\mathbf{v}_1$ 上），将相对误差压至 `float32` 舍入级别（$\sim 10^{-7}$）。

<!--en:6e99c590-->
::: {.slide title="分组查询（GQA）与多查询注意力（MQA）"}

<!--en:88e40e22-->
[键值头共享]{.kicker}

<!--en:6067d522-->
- **生成瓶颈**：自回归解码将过去的键与值缓存在 GPU 显存中（每层每词元 $2 \cdot H \cdot d_h$ 个浮点数）。

<!--en:5e53a177-->
- **GQA（$H_{\textrm{kv}} < H$）与 MQA（$H_{\textrm{kv}} = 1$）**：每组 $H / H_{\textrm{kv}}$ 个查询头共享一个键值头，将 KV 缓存缩减 $H / H_{\textrm{kv}}$ 倍（如 16 位 GPT-2 small 上从 $12 \to 4$ 时，每词元缓存由 $36\text{ KiB} \to 12\text{ KiB}$）。

<!--en:e79e3c2e-->
- **子空间容量条件**：共享值头对每个词元张成 $H_{\textrm{kv}} d_h$ 个坐标，因此复制 $d_v$ 维值需要 $H_{\textrm{kv}} d_h \ge d_v$：

<!--en:11758bf4-->
![MHA、GQA 与 MQA 的键值头共享拓扑。](../img/mdl-transformers-gqa.svg){.nostretch width=100%}

<!--en:eb302660-->
::: {.slide title="在双复制任务上测试键值头共享"}

<!--en:63a4df4c-->
[GQA 与 MQA 实验]{.kicker}

<!--en:3d36885e-->
在 $d = 16$、$d_v = 8$ 下评估 $(H, H_{\textrm{kv}}) \in \{(2, 1), (4, 2), (4, 1)\}$，验证子空间容量阈值 $H_{\textrm{kv}} d_h \ge d_v$：

<!--en:656fed8b-->
- **足够的值宽度（$(2, 1)$ 与 $(4, 2)$）**：两者均满足 $H_{\textrm{kv}} d_h = 8 = d_v$，仅用 $768$ 参数（而非 $1{,}024$）便将双复制任务求解至机器精度（$\sim 10^{-7}$）。

<!--en:17410334-->
- **值瓶颈（$(4, 1)$）**：虽有四个查询头（四组不同权重），但共享值坐标仅 $H_{\textrm{kv}} d_h = 1 \times 4 = 4 < 8$，退回至 $0.71$ 误差下界。

<!--en:cf220479-->
::: {.slide title="自注意力对比交叉注意力"}

<!--en:0bb26711-->
[输入路由]{.kicker}

<!--en:2bb81190-->
- **自注意力（`attention(X, X, X)`）**：查询、键与值均来自同一序列 $\mathbf{X} \in \mathbb{R}^{n \times d}$，生成 $n \times n$ 得分矩阵。

<!--en:1a3e9b40-->
- **交叉注意力（`attention(A, B, B)`）**：查询来自目标 $\mathbf{A} \in \mathbb{R}^{n \times d}$，键与值来自源 $\mathbf{B} \in \mathbb{R}^{m \times d}$，生成 $n \times m$ 得分矩阵。

<!--en:2d72d086-->
- **源序列置换不变性**：在无掩码交叉注意力中，置换源矩阵的行（$\mathbf{B} \mapsto \boldsymbol{\Pi}\mathbf{B}$）使 $\mathbf{A}$ 中每个查询的输出保持不变。

<!--en:21aa31d3-->
::: {.slide title="概念自测：多头、浮点运算与 GQA 容量"}

<!--en:929b7671-->
[概念自测]{.kicker}

<!--en:805ea78e-->
检验你对多头缩放与容量下界的理解：

<!--en:5f1d915c-->
1. **浮点运算交叉点**：对于隐藏宽度 $d = 4{,}096$、$H = 32$ 头（$d_h = 128$）的层，在什么序列长度 $n$ 处二次方打分与混合浮点运算（$4n^2 d$）等于线性 QKVO 投影浮点运算（$8nd^2$）？将 $H$ 改为 $64$ 会改变这一交叉点吗？

<!--en:ef42c541-->
2. **一般 $k$ 值复制下界**：若单个查询用 $H$ 个头（固定注意力权重矩阵 $\mathbf{A} \in \mathbb{R}^{H \times k}$）检索 $k$ 个独立高斯值 $[\mathbf{v}_1; \ldots; \mathbf{v}_k]$，最小相对平方误差是多少？

<!--en:9fe3f06f-->
3. **词序不变性**：若将 *Alice* 与 *Bob* 互换构成“*Bob gave Alice the book*”，$H = 12$ 头的无掩码自注意力在 *gave* 处的输出会改变吗？

<!--en:557b98b6-->
**答案**：

<!--en:95eb8e22-->
1. **$n = 2d = 8{,}192$ 个词元**（$4n^2d = 8nd^2 \iff n = 2d$）。将 $H$ 改为 $64$ 既不改变两项主阶浮点运算，也不改变交叉点。

<!--en:205a0e31-->
2. **$1 - \operatorname{rank}(\mathbf{A}) / k$**（前提是输出空间足够 $H d_h \ge k d_v$）；当 $H = 1$ 且 $k = 2$ 时，$\operatorname{rank}(\mathbf{A}) = 1$，给出 $1 - 1/2 = 1/2$。

<!--en:abe3e9d3-->
3. **不会**。互换两个词元会在每个头中同步置换它们的键与值，因此 *gave* 处的加权和完全相同——这正是位置编码的动因（§{sec_positional-information}）。

<!--en:0492d443-->
::: {.slide title="小结：自注意力与多头注意力"}

<!--en:c5a222f8-->
[本节要点]{.kicker}

<!--en:f1d94201-->
| 概念 / 变体 | 数学形式 / 维度 | 参数量与浮点运算 | 核心能力 / 瓶颈 |

<!--en:b08a16e8-->
| **单头（$H=1$）** | $\mathrm{softmax}\!\left(\frac{\mathbf{X}\mathbf{W}_q(\mathbf{X}\mathbf{W}_k)^\top}{\sqrt{d_h}}\right)\mathbf{X}\mathbf{W}_v$ | $3d d_h$ 参数；$O(nd d_h + n^2 d_h)$ | 每查询仅 1 组混合；双值复制均方误差 $\ge 1/2$ |

<!--en:9bf608b4-->
| **独立 $\mathbf{W}_q \neq \mathbf{W}_k$** | 非对称得分矩阵 $\mathbf{Q}\mathbf{K}^\top$ | 解耦查询与键子空间 | 摆脱共享映射的半正定界 $s_{ij} \le \sqrt{s_{ii}s_{jj}}$ |

<!--en:cdfc0045-->
| **多头（MHA）** | $[\mathbf{Z}_1, \ldots, \mathbf{Z}_H]\mathbf{W}_o$，$d_h = d/H$ | **$4d^2$ 参数；$8nd^2 + 4n^2d$ 浮点运算** | 以与 $H$ 无关的开销为每查询提供 $H$ 组混合 |

<!--en:3d0b6926-->
| **分组查询（GQA）** | $H$ 个查询头共享 $H_{\textrm{kv}}$ 个键值头 | $(2 + 2 H_{\textrm{kv}}/H)d^2$ 参数 | 生成 KV 缓存缩减 $H/H_{\textrm{kv}}$ 倍；需 $H_{\textrm{kv}}d_h \ge d_v$ |

<!--en:a1ea2100-->
| **多查询（MQA）** | 全部 $H$ 个查询头共享 $H_{\textrm{kv}} = 1$ 个键值头 | $(2 + 2/H)d^2$ 参数 | 最大化 $H\times$ KV 缓存缩减 |

<!--en:a2172bd7-->
| **交叉注意力** | `attention(A, B, B)`（$n$ 查询，$m$ 键） | $O((n+m)d^2 + nmd)$ 浮点运算 | 将信息从源 $\mathbf{B}$ 路由至目标 $\mathbf{A}$ |
