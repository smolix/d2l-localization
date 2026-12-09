<!--en:91da4742-->
# 全局向量的词嵌入（GloVe）

<!--en:2eb0d8a2-->
上下文窗口内的词–词共现可能携带丰富的语义信息。例如，在一个大型语料库中，词“solid”与“ice”共现的可能性高于与“steam”共现，而词“gas”与“steam”共现的频率则可能高于与“ice”共现。此外，这类共现的全局语料库统计量可以预先计算，从而提升训练效率。为了利用整个语料库中的统计信息来训练词嵌入，我们先回顾 :numref:`subsec_skip-gram` 中的跳元模型，但改用共现计数等全局语料库统计量来重新审视它。

<!--en:1e30bde7-->
## 带全局语料统计的跳元模型

<!--en:246a277a-->
在跳元模型中，将给定词 $w_i$ 时生成词 $w_j$ 的条件概率 $P(w_j\mid w_i)$ 记作 $q_{ij}$，则有：

<!--en:9c4233ba-->
其中，对于任意索引 $i$，向量 $\mathbf{v}_i$ 和 $\mathbf{u}_i$ 分别表示词 $w_i$ 作为中心词和上下文词，且 $\mathcal{V} = \{0, 1, \ldots, |\mathcal{V}|-1\}$ 是词表的索引集。

<!--en:11aaf0bf-->
考虑在语料库中可能出现多次的词 $w_i$。在整个语料库中，所有以 $w_i$ 为中心词的上下文词构成一个*允许同一元素出现多次*的词索引*多重集*（multiset）$\mathcal{C}_i$。对任意元素，其实例个数称为它的*重数*（multiplicity）。举例说明，假设词 $w_i$ 在语料库中出现两次，且在两个上下文窗口中以 $w_i$ 为中心词的上下文词索引分别为 $k, j, m, k$ 和 $k, l, k, j$。于是多重集 $\mathcal{C}_i = \{j, j, k, k, k, k, l, m\}$，其中元素 $j, k, l, m$ 的重数分别为 2、4、1、1。

<!--en:194008a7-->
现在，让我们将多重集 $\mathcal{C}_i$ 中的元素 $j$ 的重数表示为 $x_{ij}$。这是词 $w_j$（作为上下文词）和词 $w_i$（作为中心词）在整个语料库的同一上下文窗口中的全局共现计数。使用这样的全局语料库统计，跳元模型的损失函数等价于：

<!--en:351e3219-->
我们进一步用 $x_i$ 表示所有以 $w_i$ 为中心词的上下文窗口中上下文词的总数，即 $|\mathcal{C}_i|$。设 $p_{ij}$ 为给定中心词 $w_i$ 时生成上下文词 $w_j$ 的条件概率 $x_{ij}/x_i$，则 :eqref:`eq_skipgram-x_ij` 可以重写为：

<!--en:ddb2218c-->
在 :eqref:`eq_skipgram-p_ij` 中，$-\sum_{j\in\mathcal{V}} p_{ij} \log\,q_{ij}$ 计算全局语料统计的条件分布 $p_{ij}$ 和模型预测的条件分布 $q_{ij}$ 的交叉熵。如上所述，这一损失也按 $x_i$ 加权。在 :eqref:`eq_skipgram-p_ij` 中最小化损失函数将使预测的条件分布接近全局语料库统计中的条件分布。

<!--en:72a347da-->
虽然交叉熵损失函数通常用于测量概率分布之间的距离，但在这里可能不是一个好的选择。一方面，正如我们在 :numref:`sec_approx_train` 中提到的，规范化 $q_{ij}$ 的代价在于整个词表的求和，这在计算上可能非常昂贵。另一方面，来自大型语料库的大量罕见事件往往被交叉熵损失建模，从而赋予过多的权重。

<!--en:05dca3a8-->
## GloVe 模型

<!--en:e3f20cd8-->
有鉴于此，*GloVe* 模型基于平方损失 :cite:`Pennington.Socher.Manning.2014` 对跳元模型做了三个修改：

<!--en:b82eab6d-->
1. 使用变量 $p'_{ij}=x_{ij}$ 和 $q'_{ij}=\exp(\mathbf{u}_j^\top \mathbf{v}_i)$ 而非概率分布，并取两者的对数。所以平方损失项是 $\left(\log\,p'_{ij} - \log\,q'_{ij}\right)^2 = \left(\mathbf{u}_j^\top \mathbf{v}_i - \log\,x_{ij}\right)^2$。

<!--en:3e5c7ba5-->
2. 为每个词 $w_i$ 添加两个标量模型参数：中心词偏置 $b_i$ 和上下文词偏置 $c_i$。

<!--en:54088f08-->
3. 用权重函数 $h(x_{ij})$ 替换每个损失项的权重，其中 $h(x)$ 在区间 $[0, 1]$ 上单调递增。

<!--en:5d8830a4-->
综上所述，训练 GloVe 就是最小化以下损失函数：

<!--en:d78e93e4-->
对于权重函数，建议的选择是：当 $x < c$（例如，$c = 100$）时，$h(x) = (x/c) ^\alpha$（例如 $\alpha = 0.75$）；否则 $h(x) = 1$。在这种情况下，由于 $h(0)=0$，为了提高计算效率，可以省略任意 $x_{ij}=0$ 的平方损失项。例如，当使用小批量随机梯度下降进行训练时，在每次迭代中，我们随机抽样一小批量*非零*的 $x_{ij}$ 来计算梯度并更新模型参数。注意，这些非零的 $x_{ij}$ 是预先计算的全局语料库统计数据；因此，该模型 GloVe 被称为*全局向量*。

<!--en:0d2c2dfa-->
需要强调的是，如果词 $w_i$ 出现在词 $w_j$ 的上下文窗口中，那么*反之亦然*，因此 $x_{ij}=x_{ji}$。与拟合非对称条件概率 $p_{ij}$ 的 word2vec 不同，GloVe 拟合的是对称的 $\log \, x_{ij}$。因此，任意词的中心词向量和上下文词向量在 GloVe 模型中数学上等价；但在实践中，由于初始化值不同，同一个词在训练后得到的两组向量仍可能数值有别，为此 GloVe 将二者相加作为最终输出向量。

<!--en:6a5d7320-->
## 从条件概率比值理解 GloVe 模型

<!--en:1597506a-->
我们还可以从另一个视角来理解 GloVe 模型。沿用 :numref:`subsec_skipgram-global` 的记号，设 $p_{ij} \stackrel{\textrm{def}}{=} P(w_j \mid w_i)$ 为语料库中以 $w_i$ 为中心词生成上下文词 $w_j$ 的条件概率。本节通篇约定 $p$ 的*第一个*下标表示作为条件的*中心*词，*第二个*下标表示被生成的*上下文*词；因此下文的 $p_{ji}$ 表示“给定中心词 $w_j$ 时上下文词 $w_i$ 的条件概率”。:numref:`tab_glove` 列出了大规模语料统计下给定词“ice”和“steam”时的若干共现概率及其比值。

<!--en:64874a3c-->
: 大规模语料库中的词–词共现概率及其比值（改编自 :citet:`Pennington.Socher.Manning.2014` 表 1）

<!--en:a9770e51-->
|$w_k$=|solid|gas|water|fashion|

<!--en:7ef09a65-->
从 :numref:`tab_glove` 中，我们可以观察到以下几点：

<!--en:69a3cea6-->
* 对于与“ice”相关而与“steam”无关的词 $w_k$（如 $w_k=\textrm{solid}$），我们预期共现概率比值较大，例如表中的 8.9。

<!--en:f679da8f-->
* 对于与“steam”相关而与“ice”无关的词 $w_k$（如 $w_k=\textrm{gas}$），我们预期共现概率比值较小，例如表中的 0.085。

<!--en:ba383f13-->
* 对于与“ice”和“steam”都相关的词 $w_k$（如 $w_k=\textrm{water}$），我们预期共现概率比值接近 1，例如表中的 1.36。

<!--en:4e25911e-->
* 对于与“ice”和“steam”都无关的词 $w_k$（如 $w_k=\textrm{fashion}$），我们预期共现概率比值同样接近 1，例如表中的 0.96。

<!--en:82249589-->
由此可见，共现概率比值能够直观刻画词与词之间的关系。因此，我们可以设计一个以三个词向量为自变量的函数来拟合该比值。对于以 $w_j$ 和 $w_k$ 为中心词（对应 :numref:`tab_glove` 中的“ice”和“steam”）、以 $w_i$ 为共同上下文词的共现概率比值 ${p_{ji}}/{p_{ki}}$，我们希望用某个函数 $f$ 加以拟合：

<!--en:54f28809-->
在 $f$ 的众多可能形式中，下面选取一种自然的设计。由于共现概率比值是标量，我们要求 $f$ 为标量函数，例如 $f(\mathbf{v}_j, \mathbf{v}_k, \mathbf{u}_i) = f\left((\mathbf{v}_j - \mathbf{v}_k)^\top \mathbf{u}_i\right)$。交换 :eqref:`eq_glove-f` 中的词索引 $j$ 和 $k$，必有 $f(x)f(-x)=1$ 成立，因此一种合理的取法是 $f(x)=\exp(x)$，即：

<!--en:b54f58dc-->
现在取 $\exp\left(\mathbf{v}_j^\top \mathbf{u}_i\right) \approx \alpha p_{ji}$，其中 $\alpha$ 为常数。由于 $p_{ji}=x_{ji}/x_j$，两边取对数可得 $\mathbf{v}_j^\top \mathbf{u}_i \approx \log\,\alpha + \log\,x_{ji} - \log\,x_j$。将下标重命名（$j \to i$ 且 $i \to j$）使最终关系回到常规记法（中心词 $w_i$、上下文词 $w_j$），再将 $-\log\alpha + \log x_i$ 吸收进偏置项（中心词偏置 $b_i$ 与上下文词偏置 $c_j$），即得

<!--en:a63f95cb-->
通过对 :eqref:`eq_glove-square` 的加权平方误差的度量，得到了 :eqref:`eq_glove-loss` 的 GloVe 损失函数。

<!--en:30ac03ff-->
## 小结

<!--en:6be9b6cd-->
* 可以用词–词共现计数等全局语料库统计量来解释跳元模型。

<!--en:0bcbc0a5-->
* 交叉熵损失可能不是衡量两种概率分布差异的好选择，特别是对于大型语料库。GloVe 使用平方损失来拟合预先计算的全局语料库统计数据。

<!--en:3d59ad64-->
* 对于 GloVe 中的任意词，中心词向量和上下文词向量在数学上是等价的。

<!--en:eaa2b05f-->
* GloVe 可以从词-词共现概率的比率来解释。

<!--en:2294243a-->
## 练习

<!--en:9a410f82-->
1. 如果词 $w_i$ 和 $w_j$ 在同一上下文窗口中同时出现，我们如何使用它们在文本序列中的距离来重新设计计算条件概率 $p_{ij}$ 的方法？提示：参见 GloVe 论文 :cite:`Pennington.Socher.Manning.2014` 的第 4.2 节。

<!--en:449def80-->
1. 对于任何一个词，它的中心词偏置和上下文偏置在数学上是等价的吗？为什么？

<!--en:79d50f4d-->
1. 记 $X = \sum_{i, j} x_{ij}$，定义逐点互信息 $\textrm{PMI}_{ij} = \log \left(x_{ij} X / (x_i x_j)\right)$，其中 $x_j = \sum_i x_{ji}$ 与正文一致。
    1. 证明：将偏置固定为 $b_i = \log x_i - \frac{1}{2} \log X$ 与 $c_j = \log x_j - \frac{1}{2} \log X$ 时，关系（:eqref:`eq_glove-square`）化为 $\mathbf{u}_j^\top \mathbf{v}_i \approx \textrm{PMI}_{ij}$。
    1. 假设某个词的出现频率翻倍而与它共现的词分布保持不变，使其所在行和列的所有计数同时翻倍：$\log x_{ij}$ 与 $\textrm{PMI}_{ij}$ 中哪一个保持近似不变？偏置项因此吸收了什么因素？
    1. 对从未共现过的两个词，$\textrm{PMI}_{ij}$ 是多少？权重函数满足 $h(0) = 0$ 是如何规避这一问题的？将其与带 $K$ 个噪声词的负采样跳元模型（点积近似拟合 $\textrm{PMI}_{ij} - \log K$ :cite:`Levy.Goldberg.2014`）对比。

<!--en:780dc96a-->
1. :eqref:`eq_glove-square` 的推导要求 $f(x) f(-x) = 1$，并据此选取了 $f(x) = \exp(x)$。
    1. 证明对任意奇函数 $g$，$f(x) = \exp(g(x))$ 都满足该条件，因而仅凭这一条件并不能唯一确定指数函数。
    1. 下一步推导其实用到了更强的性质：对任意向量都将 $f\left((\mathbf{v}_j - \mathbf{v}_k)^\top \mathbf{u}_i\right)$ 写作 $f(\mathbf{v}_j^\top \mathbf{u}_i) / f(\mathbf{v}_k^\top \mathbf{u}_i)$，即对任意实数 $a$ 和 $b$ 都有 $f(a - b) = f(a) / f(b)$。证明满足该性质的任意正值连续函数 $f > 0$ 必形如 $f(x) = \exp(\lambda x)$（$\lambda$ 为常数）。
    1. 解释为什么常数 $\lambda$ 的具体取值对模型没有影响。

<!--en:fc975f42-->
1. 设 $\mathbf{A}$ 为任意可逆 $d \times d$ 矩阵。
    1. 证明将每个 $\mathbf{v}_i$ 替换为 $\mathbf{A} \mathbf{v}_i$、将每个 $\mathbf{u}_j$ 替换为 $\mathbf{A}^{-\top} \mathbf{u}_j$ 时，损失函数（:eqref:`eq_glove-loss`）保持不变。
    1. 在 $\mathbf{u}_j^\top \mathbf{v}_i$、$\mathbf{v}_i^\top \mathbf{v}_k$ 以及 $\mathbf{v}_i$ 与 $\mathbf{v}_k$ 的余弦相似度这三个量中，哪些对任意可逆矩阵 $\mathbf{A}$ 都保持不变？哪些仅对正交矩阵 $\mathbf{A}$ 保持不变？
    1. 既然损失函数本身无法区分不同的 $\mathbf{A}$，那么是什么决定了训练所得向量之间的余弦相似度？这对直接解读词向量的单个坐标意味着什么？

<!--en:c891a305-->
[讨论](https://d2l.discourse.group/t/385)
