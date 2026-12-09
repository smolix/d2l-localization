<!--en:af0fe3df-->
# 查询、键和值

<!--en:c52a8f04-->
循环神经网络（:numref:`sec_rnn`）在尚不知晓后续预测需要哪些细节之前，就把迄今读过的一切压缩进固定大小的状态向量。例如，隐藏维度为 768 的循环模型在读取 1,024 个词元时，必须把全部 1,024 个位置浓缩进 768 个数里。

<!--en:c1071ac6-->
数据库通过原样存储记录、直到查询到达时再决定检索内容，从而避免了过早压缩。然而，精确数据库查找是不连续的：给定键值对 $\mathcal{D}=\{(2,10),(5,20)\}$，精确查询 $q=5$ 返回 $20$，而 $q=4$ 却匹配不到任何键。为了用梯度下降训练，我们将硬查找替换为*软*查找：对每个键打分——例如取负平方距离 $a(q,k)=-(q-k)^2$——再经 softmax 将得分转化为凸权重。在 $q=4$ 处，键 $2$ 与键 $5$ 的得分分别为 $-4$ 和 $-1$，对应权重 $e^{-4}/(e^{-4}+e^{-1}) \approx 0.05$ 和 $0.95$，加权值为 $0.05 \cdot 10 + 0.95 \cdot 20 \approx 19.5$。输出随查询光滑变化，可伸缩至任意数量的存储记录，且在查询前无需固定大小的瓶颈。

<!--en:00de58de-->
这种可微键值查找便是*注意力机制* :cite:`Bahdanau.Cho.Bengio.2014`。我们首先针对向量查询、键和值形式化注意力汇聚，再考察其经典的非参数前身——Nadaraya–Watson 核回归，在其中单个带宽参数控制着查找的锐度。

<!--en:347f47f9-->
## 作为可微查找的注意力

<!--en:1a70b45a-->
设 $\mathcal{D} \stackrel{\textrm{def}}{=} \{(\mathbf{k}_1, \mathbf{v}_1), \ldots, (\mathbf{k}_m, \mathbf{v}_m)\}$ 为包含 $m$ 个键值对的数据库，其中键 $\mathbf{k}_i \in \mathbb{R}^{d}$，值 $\mathbf{v}_i \in \mathbb{R}^{d_v}$。给定查询 $\mathbf{q} \in \mathbb{R}^{d}$，*注意力汇聚*返回各值的加权和：

<!--en:7cf1aaaf-->
其中 $\alpha(\mathbf{q},\mathbf{k}_i) \ge 0$ 且 $\sum_{i=1}^m \alpha(\mathbf{q},\mathbf{k}_i) = 1$。输出因而是各值的凸组合，在精确查找（独热权重向量）与平均汇聚（均匀权重 $1/m$）之间平滑插值。

<!--en:85f808ce-->
为了将任意实值兼容性得分 $a(\mathbf{q}, \mathbf{k}_i)$ 映射为凸权重，我们施加 softmax 函数（:numref:`sec_softmax`）：

<!--en:28d893ff-->
由于 $\alpha_i = 1 / \big(1 + \sum_{j \neq i} e^{a_j - a_i}\big)$，权重仅依赖得分之差 $a_j - a_i$，对所有键加上同一常数保持不变。softmax 与线性组合均关于 $\mathbf{q}$、$\mathbf{k}_i$ 和 $\mathbf{v}_i$ 可微。

<!--en:4ba4e9fd-->
作为一个具体的向量例子，取 $a(\mathbf{q}, \mathbf{k}) = -\|\mathbf{q}

<!--en:884264f4-->
- \mathbf{k}\|^2$，查询 $\mathbf{q} = (1, 1)$，键 $\mathbf{k}_1 = (1, 1)$、$\mathbf{k}_2 = (2, 1)$、$\mathbf{k}_3 = (0, 0)$，值 $\mathbf{v}_1 = (1, 3)$、$\mathbf{v}_2 = (0, 0)$、$\mathbf{v}_3 = (4, 1)$。三者得分分别为 $0$、$-1$ 和 $-2$，得到 softmax 权重 $(1, e^{-1}, e^{-2}) / (1 + e^{-1} + e^{-2}) \approx (0.67, 0.24, 0.09)$，输出为

<!--en:b5e43445-->
留意 :numref:`fig_qkv` 所示的两条性质。首先，尽管 $\mathbf{k}_1$ 与 $\mathbf{q}$ 精确匹配，它也只分得三分之二的权重；将得分整体放大 $10$ 倍（变为 $0, -10, -20$）则会把 $99.995\%$ 的权重集中到 $\mathbf{k}_1$ 上。可见，得分的幅值决定了 softmax 聚焦的锐利程度。其次，虽然 $\mathbf{v}_2 = (0, 0)$ 对求和贡献为零，它占有的 $0.24$ 权重仍会稀释其余值，把输出拉向原点。

<!--en:94d3274c-->
![查询 $\mathbf{q} = (1, 1)$ 在三个键值对上的软查找，键为 $(1, 1)$、$(2, 1)$、$(0, 0)$，值为 $(1, 3)$、$(0, 0)$、$(4, 1)$。得分 $s_i = -\|\mathbf{q} - \mathbf{k}_i\|^2$ 经 softmax 转化为和为一的权重 $\alpha_i$（左），输出 $\mathbf{o} \approx (1.0, 2.1)$ 是各值的加权和，位于以这三个值为顶点的三角形内部（右）。](../img/mdl-attention-soft-lookup.svg)

<!--en:34483fb8-->
注意力规则 :eqref:`eq_attention_pooling` 对任意条记录 $m$ 原封不动适用，使单层即可处理任意长度的序列，无需将其压缩进固定大小的状态。开销转移到了内存上：宽度 768 的循环层只需保存 768 个数，而 GPT-2 small 的一个 12 头注意力层（每头 $d = 64$）在 1,024 个词元上每头需存储 $2 \times 1{,}024 \times 64 = 131{,}072$ 个键与值元素，全部 12 个头合计约 $1.6 \times 10^6$ 个数。

<!--en:f957e553-->
## 固定核的注意力汇聚

<!--en:265b8c11-->
早在深度学习兴起之前，*Nadaraya–Watson 核回归* :cite:`Nadaraya.1964,Watson.1964` 就已将 :eqref:`eq_attention_pooling` 用于非参数回归：把训练输入视作键、训练标签视作值，并以固定相似度核作为打分规则。

<!--en:d880db0d-->
### 核函数与 Nadaraya–Watson 估计量

<!--en:bf1acd80-->
给定非负相似度核 $K(\mathbf{q}, \mathbf{k})$，例如带*带宽* $\sigma > 0$ 的高斯核，

<!--en:1797c97f-->
跨所有键规范化即得 *Nadaraya–Watson 估计量*：

<!--en:515d2a21-->
对任意严格正核，:eqref:`eq_nadaraya-watson` 等价于得分为 $a(\mathbf{q}, \mathbf{k}) = \log K(\mathbf{q}, \mathbf{k})$ 的 softmax 注意力 :eqref:`eq_softmax_attention`。对高斯核而言，$a(\mathbf{q}, \mathbf{k}) = -\|\mathbf{q} - \mathbf{k}\|^2 / (2\sigma^2)$，取 $2\sigma^2 = 1$ 即回到本节开头的例子。在密度与目标函数满足正则性条件时，当 $m \to \infty$ 且 $\sigma \to 0$ 以恰当速率趋零，$f(\mathbf{q})$ 收敛至条件期望 $\mathbb{E}[y \mid \mathbf{q}]$ :cite:`mack1982weak`。

<!--en:85398a97-->
### 带宽

<!--en:db1f1f8b-->
为了观察带宽 $\sigma$ 如何控制估计量，我们在 $[0, 5)$ 上从 $y = 2\sin(x) + x + \epsilon$（$\epsilon \sim \mathcal{N}(0, 1)$）抽取 $n = 40$ 个带噪训练观测，并在稠密网格上评估预测。

<!--en:e296f2df-->
实现计算所有成对查询–键距离，评估高斯核，对每个查询行规范化，再与 `y_train` 相乘。

<!--en:a5e6c63a-->
当 $\sigma \to 0$ 时，全部权重集中于最近训练点（1-最近邻插值）；当 $\sigma \to \infty$ 时，全部权重趋向 $1/n$（全局样本均值）。下面绘制 $\sigma \in \{0.1, 0.5, 2.0\}$ 的曲线。

<!--en:7b82baf1-->
窄带宽（$\sigma = 0.1$）过拟合单个含噪标签，而宽带宽（$\sigma = 2.0$）过度平滑并趋向一条水平线。居中的 $\sigma = 0.5$ 在大部分区间紧贴真实曲线，仅在所有邻居偏于一侧的边界附近略有偏离。实践中可通过留一交叉验证选择 $\sigma$，只需将权重矩阵对角线置零并重新按行规范化即可（练习 :exref:`ex_queries-keys-values-learned-metric`）。

<!--en:14809aef-->
更一般地，$1/\sigma^2$ 充当逆温度，在送入 softmax 之前乘在原始得分 $-\tfrac{1}{2}(q - k)^2$ 上。放大得分会拉大成对差距，推动 softmax 逼近独热查找；缩小得分则压缩差距，推动 softmax 趋向均匀平均。我们在点积注意力中也将见到完全相同的温度缩放（:numref:`sec_attention-scoring-functions`）。

<!--en:45db0849-->
## 作为诊断工具的注意力权重

<!--en:3e3b98d5-->
由于注意力矩阵 $\mathbf{A}$ 的每一行都是键上的概率分布，将 $\mathbf{A}$ 绘制成热力图便能显示每个查询查阅了哪些键。

<!--en:d3a79b80-->
在 $\sigma = 0.1$ 时，权重集中在最近训练输入周围的狭窄对角带内；在 $\sigma = 2.0$ 时，权重广泛铺开在整个数据集上：没有任何权重超过均匀值 $1/40 = 0.025$ 的约两倍；最大值约 $0.05$ 出现在边界处的查询上，而其远端键的权重仍只有约 $0.002$。

<!--en:48cfc3c4-->
在深度网络中审视注意力热力图时需牢记两条注意事项：

<!--en:12500eef-->
1. **权重显示层看向何处，而非它传递了什么**：即使某个键的值向量为零（如前文向量示例中的 $\mathbf{v}_2 = (0, 0)$），或落入下游投影的零空间，该键仍可能获得很大的注意力权重。验证一个头的因果作用需要干预实验（:numref:`sec_what-attention-computes`）。

<!--en:b73e3f57-->
2. **固定核强加了静态相似度度量**：在 :eqref:`eq_nadaraya-watson` 中，所有查询都使用输入空间中的同一欧氏距离。然而在序列建模中，相关性取决于上下文与任务——动词可能需要数个词元之外的句法主语。因此，可学习注意力层会在打分前将输入投影到可训练的查询、键和值空间。

<!--en:30ac03ff-->
## 小结

<!--en:940d33e8-->
注意力汇聚计算值向量的凸组合 $\sum_i \alpha(\mathbf{q}, \mathbf{k}_i)\mathbf{v}_i$，其 softmax 权重 $\alpha(\mathbf{q}, \mathbf{k}_i)$ 在精确字典查找与均匀平均汇聚之间平滑插值。不同于固定大小的循环状态，注意力以与键值对数量 $m$ 无关的规则直接访问所有存储的键值对，而工作内存随 $m$ 线性增长。Nadaraya–Watson 核回归对应采用固定欧氏相似度核的注意力汇聚，其带宽 $\sigma$ 充当控制偏差–方差权衡的 softmax 温度。尽管注意力热力图可直观展示查询–键对齐，但要超越固定的输入空间距离，还需引入可训练投影与学得的评分函数。

<!--en:2294243a-->
## 练习

<!--en:269b9cdf-->
1. **两个值的平均**。设键 $\mathbf{k}_1, \ldots, \mathbf{k}_m$ 构成标准正交组，得分为 $a(\mathbf{q}, \mathbf{k}) = \mathbf{q}^\top \mathbf{k}$，权重如 :eqref:`eq_softmax_attention` 所示。
    1. 对查询 $\mathbf{q} = c\,(\mathbf{k}_a + \mathbf{k}_b)$（$c > 0$），计算全部 $m$ 个权重，并证明当 $c \to \infty$ 时输出趋近 $\tfrac{1}{2}(\mathbf{v}_a + \mathbf{v}_b)$。
    1. 当 $m = 10$ 时，$c$ 至少需多大才能让选中的两个键获得至少 99% 的总权重？
    1. 现在设各键正交且满足 $\|\mathbf{k}_b\| = 2\,\|\mathbf{k}_a\|$。找出一个仍能对 $\mathbf{v}_a$ 与 $\mathbf{v}_b$ 取平均的查询，并说明此时 $\mathbf{q} = c\,(\mathbf{k}_a + \mathbf{k}_b)$ 在 $c \to \infty$ 时转而返回什么。

    *改编自 Stanford CS224N，[Assignment 4](https://web.stanford.edu/class/cs224n/assignments_w25/a4.pdf)，问题 1(b) 与 1(c)*。
   :exlabel:`ex_queries-keys-values-average-two-values`

<!--en:60f4a429-->
1. [code] **有效键数**。对单个查询的权重 $\alpha_i(q)$，定义有效键数 $n_{\textrm{eff}}(q) = 1 / \sum_i \alpha_i(q)^2$。
    1. 设值为 $y_i = g(x_i) + \epsilon_i$，噪声独立且方差为 $s^2$，键保持固定。证明估计量 :eqref:`eq_nadaraya-watson` 在 $q$ 处的方差为 $s^2 / n_{\textrm{eff}}(q)$。
    1. 根据 `nadaraya_watson` 返回的权重，针对 `sigmas` 中的每个带宽计算 `x_val` 中每个查询处的 $n_{\textrm{eff}}$，并绘制三条曲线。随后固定 `x_train`、重抽 `y_train` 中的噪声 200 次，将每个查询处估计量的标准差与 $1 / \sqrt{n_{\textrm{eff}}(q)}$ 对比。

<!--en:1878df0a-->
1. [code] **注意力的梯度**。● 设 $a(\mathbf{q}, \mathbf{k}_i) = \mathbf{q}^\top \mathbf{k}_i$ 且对 $i = 1, \ldots, m$ 有 $\mathbf{k}_i = \mathbf{v}_i$。记 $p(\mathbf{k}_i; \mathbf{q})$ 为 softmax 规范化 :eqref:`eq_softmax_attention` 在键上定义的分布。
    1. 证明
       $$\nabla_{\mathbf{q}} \mathop{\textrm{Attention}}(\mathbf{q}, \mathcal{D}) = \textrm{Cov}_{p(\mathbf{k}_i; \mathbf{q})}[\mathbf{k}_i].$$
    1. 由此推出该雅可比矩阵是半正定的，并确定对哪些数据库它为零矩阵。
    1. 设 $\mathbf{q} = c\,\mathbf{u}$，其中固定方向 $\mathbf{u}$ 使得恰有一个键取得最大得分 $\mathbf{u}^\top \mathbf{k}_i$。求 $c \to \infty$ 时该雅可比矩阵的极限，并说明这对用梯度下降训练查询意味着什么。
    1. 在 $m = 8$、$d = 4$ 的随机数据库上用自动微分验证该恒等式与极限。

<!--en:c06772d1-->
1. [code] **作为检索的软查找**。● 在 $\mathbb{R}^{16}$ 的单位球面上均匀抽取 $m$ 个键构成数据库，值 $\mathbf{v}_i$ 为索引 $i$ 的独热指示向量，用带宽为 $\sigma$、按 :eqref:`eq_nadaraya-watson` 规范化的高斯核加权，使输出恰好为权重向量。以存储键的带噪副本 $\mathbf{q} = \mathbf{k}_i + \boldsymbol{\epsilon}$（$\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \tau^2 \mathbf{I})$）发起查询。
    1. 证明对任意 $\sigma > 0$，最大权重总落在离查询最近的键上，因此带宽不影响哪个索引胜出，但会影响胜出者分得的权重份额。
    1. 无噪声时，正确键上的权重为
       $$\alpha_i = \frac{1}{1 + \sum_{j \neq i} \exp\big(-\|\mathbf{k}_i - \mathbf{k}_j\|^2 / 2\sigma^2\big)}.$$
       对随机单位向量近似取 $\mathbf{k}_i^\top \mathbf{k}_j \approx 0$，使 $\|\mathbf{k}_i - \mathbf{k}_j\|^2 \approx 2$，推导 $m = 20$ 与 $m = 200$ 时 $\alpha_i$ 降至 $0.9$ 对应的带宽。随 $m$ 增大，$\sigma$ 必须如何缩小？
    1. 为了让下一层能有效使用输出，查找需要把大部分权重集中在单个键上，而不仅仅是拿到最大份额。当 $\alpha_i \geq 0.5$ 时称查询检索成功。在 $m = 20$ 与 $m = 200$ 处分别使用 (b) 中对应 $m$ 的带宽，将 $\tau$ 从 $0$ 扫描至 $1$，绘制检索准确率随 $\tau$ 的变化曲线。用得分 $-\|\mathbf{q} - \mathbf{k}_j\|^2 / 2\sigma^2$ 的 softmax :eqref:`eq_softmax_attention` 计算权重。解释为何尽管查询到正确键的距离未变，固定 $\tau$ 下更大的 $m$ 仍会降低准确率。

<!--en:c68ac9ce-->
1. [extended] **学得的度量**。● 带学得距离的核回归 :cite:`Weinberger.Tesauro.2007` 用学得的相似度取代 :eqref:`eq_nadaraya-watson` 中的固定相似度。从 $[0, 5]^5$ 均匀抽取 $n = 200$ 个输入 $\mathbf{x}_i$，标签 $y_i = 2\sin(x_{i1}) + x_{i1} + \epsilon_i$（标准高斯噪声），从而仅第一维坐标有效。查询与键的得分为
   $$a(\mathbf{q}, \mathbf{k}) = -\tfrac{1}{2} \|\mathbf{W}(\mathbf{q} - \mathbf{k})\|^2, \qquad \mathbf{W} = \textrm{diag}(w_1, \ldots, w_5),$$
   按 :eqref:`eq_softmax_attention` 规范化，并以留一误差（$\mathbf{x}_i$ 处的估计排除 $(\mathbf{x}_i, y_i)$）拟合 $\mathbf{W}$。在 $1000$ 个新输入上相对无噪声函数度量测试误差。
    1. 通过对 $\sigma$ 做网格搜索拟合各向同性核 $w_1 = \cdots = w_5 = 1/\sigma$。
    1. 从各向同性解出发，用梯度下降拟合五个尺度。将学得的尺度与各坐标的相关性对比，并将测试误差与各向同性核以及仅使用第一维坐标并取最优带宽的预言机（oracle）对比。
    1. 比较学得度量与预言机度量的留一误差与测试误差，并在 $n = 1000$ 处重复该比较。结果揭示了从有限样本学习相似度的什么规律？
    1. 完整矩阵 $\mathbf{W} \in \mathbb{R}^{5 \times 5}$ 用同一线性变换映射查询与键，而可学习注意力则用独立矩阵 $\mathbf{W}_q$ 与 $\mathbf{W}_k$ 分别映射。指出共享线性变换所保证、而独立线性变换会丧失的得分 $a$ 的两条性质。
   :exlabel:`ex_queries-keys-values-learned-metric`

<!--en:afed111e-->
[讨论](https://d2l.discourse.group/t/36768)

<!--en:8f9a1575-->
查询、键和值：从非参数平滑到注意力<br>**可微查找 · 凸组合 · Nadaraya–Watson 核回归 · 作为温度的带宽**

<!--en:19722da5-->
::: {.slide title="为何固定大小的循环状态会丢失早期上下文"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:ba2c0c99-->
- **具体容量鸿沟**：在 GPT-2 small 规模模型（$d = 768$）读取 $n = 1{,}024$ 个词元时，词元表示共含 $1{,}024 \times 768 = 786{,}432$ 个数，而循环状态仅保留 $768$ 个数。

<!--en:e16a9f13-->
- **过早摘要**：RNN 在第 $t$ 步写入 $\mathbf{h}_t$ 时，并不知晓词元 $t$ 在 $900$ 步之后是否会被用到。

<!--en:0c1cf627-->
- **数据库替代方案**：以 $O(md)$ 内存原样存下全部 $m$ 条记录，仅在**查询**到达时检索相关值。

<!--en:3cf4ad1d-->
::: {.slide title="为何精确数据库查找无法训练"}

<!--en:aaa3d47e-->
[从硬查找到软查找]{.kicker}

<!--en:71d62326-->
- **不连续硬查找**：给定 $\mathcal{D} = \{(2, 10), (5, 20)\}$，精确查询 $q = 5$ 返回 $20$，而 $q = 4$ 找不到匹配（或在中点 $q = 3.5$ 处发生跳变）。

<!--en:f70c40a8-->
- **处处零梯度**：分段常值阶跃函数在跳变点之外平坦无变化，因此关于查询与键的导数几乎处处为零。

<!--en:6e412a61-->
- **可微松弛**：将查询与*每个*键打分，返回所有存储值的光滑 softmax 加权平均。

<!--en:2632b703-->
::: {.slide title="实例演示：两条标量记录上的软查找"}

<!--en:a94b2d66-->
[标量软查找]{.kicker}

<!--en:d404a4e6-->
- **以负平方距离打分**：在查询 $q = 4$ 处，键 $k_1 = 2$ 与 $k_2 = 5$ 的得分分别为 $a_1 = -(4-2)^2 = -4$ 和 $a_2 = -(4-5)^2 = -1$。

<!--en:18b31f9b-->
- **经 softmax 规范化**：取指数并除以 $e^{-4} + e^{-1}$，得到权重 $\alpha_1 \approx 0.047$ 和 $\alpha_2 \approx 0.953$。

<!--en:bb71774c-->
- **凸值加权和**：
  $$\textrm{Attention}(q=4, \mathcal{D}) = 0.047(10) + 0.953(20) \approx 19.53$$

<!--en:76aca579-->
::: {.slide title="向量记录上的注意力汇聚形式化"}

<!--en:6f14e397-->
[数学表述]{.kicker}

<!--en:b478bf3a-->
- **注意力汇聚**：在 $m$ 条记录 $\mathcal{D} = \{(\mathbf{k}_i, \mathbf{v}_i)\}_{i=1}^m$（$\mathbf{q}, \mathbf{k}_i \in \mathbb{R}^d$，$\mathbf{v}_i \in \mathbb{R}^{d_v}$）上：
  $$\textrm{Attention}(\mathbf{q}, \mathcal{D}) \stackrel{\textrm{def}}{=} \sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\,\mathbf{v}_i \in \mathbb{R}^{d_v}$$

<!--en:662164db-->
- **单纯形约束**：$\alpha(\mathbf{q}, \mathbf{k}_i) \ge 0$ 且 $\sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i) = 1$，将输出限定在 $\{\mathbf{v}_i\}$ 的凸包之内。

<!--en:cc17b57a-->
- **插值谱系**：独热权重 $\mathbf{e}_{i^*}$ 还原精确查找；均匀权重 $1/m$ 还原平均汇聚。

<!--en:5f49820d-->
::: {.slide title="从兼容性得分到 softmax 权重"}

<!--en:50e125bc-->
[softmax 规范化]{.kicker}

<!--en:e5d08fee-->
- **softmax 映射**：任意实值兼容性得分 $a(\mathbf{q}, \mathbf{k}_i) \in \mathbb{R}$ 通过下式映入单纯形：
  $$\alpha(\mathbf{q}, \mathbf{k}_i) = \frac{\exp(a(\mathbf{q}, \mathbf{k}_i))}{\sum_{j=1}^m \exp(a(\mathbf{q}, \mathbf{k}_j))}$$

<!--en:075e24ce-->
- **平移不变性**：给所有得分加上任意与键无关的常数 $c(\mathbf{q})$ 都会相消，因此权重仅依赖差值 $a_j - a_i$。

<!--en:1e29dadc-->
- **数值稳定性**：减去 $M = \max_j a_j$ 将所有指数上界限制为 $0$，防止上溢或 $0/0$ 下溢。

<!--en:4c94dd5e-->
::: {.slide title="实例演示：平面内的向量软查找"}

<!--en:3a19eee9-->
[二维向量查找]{.kicker}

<!--en:f017ce4e-->
- **查询 $\mathbf{q} = (1, 1)$ 查 3 条记录**：在 $s_i = -\|\mathbf{q} - \mathbf{k}_i\|^2$ 下，键 $(1,1)$、$(2,1)$、$(0,0)$ 得分 $0, -1, -2$，权重为 $(0.67, 0.24, 0.09)$。

<!--en:69cf01b8-->
- **不完全聚焦**：即便精确匹配 $\mathbf{k}_1 = \mathbf{q}$，不放大得分时也仅获 $67\%$ 权重。

<!--en:7133a94c-->
- **零值稀释**：记录 2 的值 $\mathbf{v}_2 = (0, 0)$ 对求和贡献为零，却吸走 $24\%$ 权重，将 $\mathbf{o} \approx (1.03, 2.09)$ 拉向原点。

<!--en:f8207474-->
::: {.slide title="几何视角：存储值的凸包"}

<!--en:5931bd17-->
[注意力的几何意义]{.kicker}

<!--en:df99adcc-->
- **凸包不变量**：因 $\alpha_i \ge 0$ 且 $\sum_{i=1}^m \alpha_i = 1$，输出 $\mathbf{o}$ 严格位于 $\{\mathbf{v}_1, \ldots, \mathbf{v}_m\}$ 的凸包内（即以 $(1,3)$、$(0,0)$、$(4,1)$ 为顶点的三角形）。

<!--en:796dea6f-->
- **放大得分锐化聚焦**：将所有得分乘以 $10$（变为 $0, -10, -20$）会把 $99.995\%$ 权重集中到 $\mathbf{k}_1$，将 $\mathbf{o}$ 拉到顶点 $\mathbf{v}_1 = (1, 3)$。

<!--en:c6e49d00-->
- **不可外推**：softmax 注意力只能在存储值之间插值，永远无法输出凸包之外的点。

<!--en:17b93f41-->
![软查找将得分映射为单纯形权重，并输出值三角形内部的一点。](../img/mdl-attention-soft-lookup.svg){.nostretch width=100%}

<!--en:06a0b949-->
::: {.slide title="长度无关性对比线性内存缩放"}

<!--en:d94bd695-->
[系统缩放]{.kicker}

<!--en:7bb3bd85-->
- **长度无关规则**：注意力汇聚算子 $\sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\mathbf{v}_i$ 不含与上下文长度 $m$ 绑定的参数。

<!--en:eab48098-->
- **线性键值内存**：在 GPT-2 small（$d = 768, H = 12, d_h = 64$）上 $m = 1{,}024$ 时，单头存储 $2 \times 1{,}024 \times 64 = 131{,}072$ 个浮点数（$12$ 头合计 $1.57\text{M}$ 个浮点数，对比 RNN 的 $768$ 个）。

<!--en:37b42a74-->
- **直接一跳访问**：词元 $m$ 通过 $\alpha(\mathbf{q}_m, \mathbf{k}_1)$ 直接对词元 $1$ 打分，无需循环压缩。

<!--en:c1dcc233-->
::: {.slide title="Nadaraya–Watson 核回归"}

<!--en:1e32c07a-->
[非参数统计（1964）]{.kicker}

<!--en:11a552e8-->
早在深度学习之前，Nadaraya（1964）与 Watson（1964）就将非参数回归表述为训练数据集 $\{(x_i, y_i)\}_{i=1}^n$ 上的注意力汇聚：

<!--en:9bcfebbb-->
- **数据库对应**：训练输入 $x_i$ 充当**键**，训练标签 $y_i$ 充当**值**，测试位置 $q$ 充当**查询**。

<!--en:6654a09a-->
- **等价于 softmax 注意力**：对任意严格正核 $K(q, k) > 0$，跨键规范化 $K(q, x_i)$ 等同于得分 $a(q, k) = \log K(q, k) = -\|q - k\|^2 / (2\sigma^2)$ 的 softmax 注意力。

<!--en:74878e44-->
- **统计一致性**：当 $n \to \infty$ 且带宽 $\sigma \to 0$ 以恰当速率趋零时，$f(q)$ 收敛至真实条件期望 $\mathbb{E}[y \mid x = q]$。

<!--en:ea41f332-->
::: {.slide title="合成基准与向量化实现"}

<!--en:a4fbb6b9-->
[代码实现]{.kicker}

<!--en:4a322a49-->
在 $[0, 5)$ 上从 $y = 2\sin(x) + x + \epsilon$（$\epsilon \sim \mathcal{N}(0, 1)$）抽取 $n = 40$ 个带噪观测，并通过广播计算所有查询–键距离：

<!--en:5bdf5176-->
- **广播距离矩阵**：`x_val[:, None] - x_train[None, :]` 将 `(50, 1)` 与 `(1, 40)` 广播，生成 `(50, 40)` 的成对差值矩阵 $q - k_i$。

<!--en:5af0a447-->
- **逐行规范化**：`k / k.sum(1, keepdims=True)` 在全部 $40$ 个键上规范化每个查询行，`attention_w @ y_train` 用一次矩阵向量乘算出全部 $50$ 个预测。

<!--en:eff5268f-->
::: {.slide title="带宽如何控制偏差–方差权衡"}

<!--en:76c7c8c5-->
[估计量可视化]{.kicker}

<!--en:9a99010a-->
- **窄带宽（$\sigma = 0.1$）**：低偏差、高方差；权重集中于最近训练点（$\sigma \to 0$ 时 $\to$ 1-NN 插值），追逐单点噪声毛刺。

<!--en:b23941eb-->
- **中等带宽（$\sigma = 0.5$）**：在区间内部紧贴真实曲线 $2\sin(x) + x$，仅在邻居全居一侧的边界附近略微滞后。

<!--en:95e1c9f2-->
- **宽带宽（$\sigma = 2.0$）**：高偏差、低方差；权重平坦化趋向 $1/n$，过度平滑至全局样本均值 $\bar{y}$。

<!--en:be3c1440-->
::: {.slide title="作为逆 softmax 温度的带宽"}

<!--en:7b16e109-->
[锐度旋钮]{.kicker}

<!--en:0de8192f-->
- **逆方差即温度（$\beta = 1/\sigma^2$）**：
  $$\alpha_i(q) = \mathrm{softmax}_i\!\left(\frac{1}{\sigma^2} \cdot \left(-\frac{1}{2}\|q - k_i\|^2\right)\right)$$

<!--en:b5341294-->
- **低温（$\sigma \to 0$，大 $1/\sigma^2$）**：拉大成对得分差 $\Delta a / \sigma^2 \to \infty$，推动 softmax 逼近**独热 argmax** 查找。

<!--en:7f9e7b88-->
- **高温（$\sigma \to \infty$，小 $1/\sigma^2$）**：压缩得分差趋向零，推动权重趋向**均匀 $1/n$** 平均（令 $\sigma: 2.0 \to 0.1$ 会把得分差放大 $400\times$）。

<!--en:69afbca0-->
::: {.slide title="有效键数与估计量方差"}

<!--en:94526b3d-->
[统计诊断]{.kicker}

<!--en:e66a440c-->
一次查询的预测实际用到了多少个键？若 $y_i = g(x_i) + \epsilon_i$ 且观测噪声独立、满足 $\textrm{Var}(\epsilon_i) = s^2$，则注意力估计的条件方差为：

<!--en:2bcca72a-->
- **有效样本量 $n_{\textrm{eff}}(q) \in [1, n]$**：度量在查询 $q$ 处实际参与平均的训练值数量。

<!--en:cb736376-->
- **独热极限（$\sigma \to 0$）**：$\sum_i \alpha_i^2 = 1$ $\to$ $n_{\textrm{eff}}(q) = 1$，保留完整的单观测噪声方差 $s^2$。

<!--en:bc572e8a-->
- **均匀极限（$\sigma \to \infty$）**：$\alpha_i = 1/n$ $\to$ $\sum_i \alpha_i^2 = 1/n$ $\to$ $n_{\textrm{eff}}(q) = n$，将噪声方差降至 $s^2/n$。

<!--en:fec6abe7-->
::: {.slide title="审视注意力权重热力图"}

<!--en:9b77dc58-->
[视觉诊断]{.kicker}

<!--en:7eb06795-->
- **行随机矩阵**：$\mathbf{A} \in \mathbb{R}^{n_q \times n_k}$ 的每一行都是单个查询在所有键上的概率分布。

<!--en:f2c95b23-->
- **$\sigma = 0.1$ 时的对角带**：排序后的查询与键形成一条细窄的对角脊，每个查询仅查阅 $2$～$3$ 个局部键。

<!--en:97515ffb-->
- **$\sigma = 2.0$ 时的弥散薄片**：概率质量铺开至几乎全部 $40$ 个键，至多约为均匀基线 $1/40 = 0.025$ 的两倍（边界处峰值 $\approx 0.05$）。

<!--en:7316f363-->
::: {.slide title="陷阱 1：越界查询与下溢"}

<!--en:48ee3cb6-->
[数值与统计陷阱]{.kicker}

<!--en:67310bb4-->
- **凸包钳制**：当 $q \to \infty$ 超出 $[0, 5)$ 时，最近的边界键 $x_{\max}$ 主导其余所有键，因此 $f(q) \to y_{\max}$（一条无法跟踪线性趋势的平坦渐近线）。

<!--en:703af4ae-->
- **Float32 下溢为 `NaN`**：在 $q = 15, \sigma = 0.5$ 处，指数 $-(q - x_i)^2/(2\sigma^2) < -200$ 使 `float32` 下的 $\exp(-200) \to 0.0$，导致 `k / k.sum()` 计算出 `0.0 / 0.0 = NaN`。

<!--en:dc5c02ee-->
- **修复**：将对数得分 $-(q - k_i)^2/(2\sigma^2)$ 直接传入带最大值相减的 `softmax`。

<!--en:04547451-->
::: {.slide title="陷阱 2：为何固定核与热力图会误导"}

<!--en:b088e25c-->
[可解释性与建模局限]{.kicker}

<!--en:061bb831-->
在构建深度注意力层之前，牢记固定核汇聚的两项根本局限：

<!--en:79b7426d-->
- **1. 注意力权重显示层看向何处，而非传递了什么**：在二维向量示例中，键 $\mathbf{k}_2 = (2, 1)$ 占了 $24\%$ 注意力权重，而其值 $\mathbf{v}_2 = (0, 0)$ 什么也没传递。在深度网络中，若被高度关注的词元其值落在下游投影零空间内，则因果效应为零。

<!--en:55652c32-->
- **2. 固定输入空间度量无法刻画句法或任务相关性**：Nadaraya–Watson 用单一各向同性带宽 $\sigma$ 在原始输入坐标中度量欧氏距离 $\|q - k\|^2$。

<!--en:5734ac5e-->
- **深度网络为何学习投影**：在语言或视觉中，动词寻找主语或代词寻找先行词都需要**学得的查询、键和值投影**（$\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v$），由任务本身定义相似度。

<!--en:254c6e82-->
::: {.slide title="概念自测：软查找、带宽与缩放"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:793a3cfa-->
从 softmax 注意力方程推导以下三道题：

<!--en:6c0b2326-->
1. **带宽减半**：在带宽 $\sigma$ 下，两个键的注意力权重之比为 $\alpha_1 / \alpha_2 = 2 : 1$。若将带宽减半至 $\sigma / 2$，新的权重之比 $\alpha_1' / \alpha_2'$ 是多少？

<!--en:1047c934-->
2. **标准正交键取平均**：设 $\mathbf{k}_1, \ldots, \mathbf{k}_m$ 标准正交，点积得分为 $a(\mathbf{q}, \mathbf{k}_i) = \mathbf{q}^\top \mathbf{k}_i$。当 $c \to \infty$ 时，查询 $\mathbf{q} = c\,(\mathbf{k}_1 + \mathbf{k}_2)$ 的注意力输出趋向什么？

<!--en:9657b2e1-->
3. **查询梯度消失**：当 $c \to \infty$ 且 $\boldsymbol{\alpha}$ 收敛为落在单个胜出键上的独热向量时，梯度 $\nabla_{\mathbf{q}} \textrm{Attention}(\mathbf{q}, \mathcal{D})$ 会怎样？

<!--en:557b98b6-->
**答案**：

<!--en:70cf0cc0-->
1. **$16 : 1$**。带宽 $\sigma$ 减半会使 $1/\sigma^2$ 乘以 $4$，因此得分差 $\Delta$ 变为 $4\Delta$，$e^{4\Delta} = (e^\Delta)^4 = 2^4 = 16$。

<!--en:81265ac4-->
2. **收敛至 $\frac{1}{2}(\mathbf{v}_1 + \mathbf{v}_2)$**。键 $1$ 与键 $2$ 以得分 $c$ 并列第一，其余所有键得分为 $0$，因此两者权重各自趋近 $e^c / (2e^c + m - 2) \to 1/2$。

<!--en:6324fae3-->
3. **梯度消失（$\to \mathbf{0}$）**。一旦单个键占据权重 $1$，对 $\mathbf{q}$ 的微小扰动几乎不改变权重，softmax 雅可比矩阵饱和。

<!--en:7e5ca085-->
::: {.slide title="小结：可微键值查找"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:33942d70-->
- **软凸汇聚**：$\textrm{Attention}(\mathbf{q}, \mathcal{D}) = \sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\,\mathbf{v}_i$，其中 $\boldsymbol{\alpha} \in \Delta^{m-1}$。

<!--en:3ab4e260-->
- **温度与有效键数**：带宽 $\sigma$ 在最近邻（$\sigma \to 0, n_{\textrm{eff}} \to 1$）与均匀均值（$\sigma \to \infty, n_{\textrm{eff}} \to m$）之间插值。

<!--en:646fd4d6-->
- **减最大值稳态**：减去 $m(\mathbf{q}) = \max_j a(\mathbf{q}, \mathbf{k}_j)$ 可避免 `0/0 = NaN` 下溢。
