<!--en:d7af40a3-->
# 近似训练

<!--en:8dad6039-->
回想一下我们在 :numref:`sec_word2vec` 中的讨论。跳元模型的主要思想是在 :eqref:`eq_skip-gram-softmax` 中使用 softmax 运算来计算给定中心词 $w_c$ 时生成上下文词 $w_o$ 的条件概率，其对应的对数损失由 :eqref:`eq_skip-gram-log` 的相反数给出。

<!--en:76205ba2-->
受 softmax 运算性质的制约，由于上下文词可能是词典 $\mathcal{V}$ 中的任意词，:eqref:`eq_skip-gram-log` 的相反数包含项数与整个词表大小相同的求和。因此，:eqref:`eq_skip-gram-grad` 中跳元模型的梯度计算与 :eqref:`eq_cbow-gradient` 中连续词袋模型的梯度计算都包含该求和。遗憾的是，在往往包含数十万乃至数百万词的大型词典上求和计算梯度，开销极其高昂！

<!--en:f446d885-->
为了降低上述计算复杂度，本节将介绍两种近似训练方法：*负采样*和*分层 softmax*。由于跳元模型和连续词袋模型的相似性，我们将以跳元模型为例来描述这两种近似训练方法。

<!--en:e447f7da-->
## 负采样

<!--en:1387149f-->
负采样修改了原目标函数。给定中心词 $w_c$ 的上下文窗口，任意（上下文）词 $w_o$ 来自该上下文窗口这一事实可视为一个事件，其概率建模为：

<!--en:b3a900c7-->
其中 $\sigma$ 使用了 sigmoid 激活函数的定义：

<!--en:73d581b1-->
让我们从最大化文本序列中所有这些事件的联合概率开始训练词嵌入。具体而言，给定长度为 $T$ 的文本序列，以 $w^{(t)}$ 表示时间步 $t$ 的词，并使上下文窗口为 $m$，考虑最大化联合概率：

<!--en:dd2f01cf-->
然而，:eqref:`eq-negative-sample-pos` 只考虑涉及正样本的那些事件。因此，仅当所有词向量都等于无穷大时，:eqref:`eq-negative-sample-pos` 中的联合概率才达到最大值 1。当然，这样的结果毫无意义。为了使目标函数更有意义，*负采样*（negative sampling）添加了从预定义分布中采样出的负样本。

<!--en:a76159c9-->
用 $S$ 表示上下文词 $w_o$ 来自中心词 $w_c$ 的上下文窗口这一事件。对于这个涉及 $w_o$ 的事件，我们从预定义分布 $P(w)$ 中采样 $K$ 个不在该上下文窗口中的*噪声词*（noise word）。用 $N_k$ 表示噪声词 $w_k$（$k=1, \ldots, K$）不在 $w_c$ 的上下文窗口中的事件。假设涉及正样本和负样本的这些事件 $S, N_1, \ldots, N_K$ 相互独立，则负采样将 :eqref:`eq-negative-sample-pos` 中仅涉及正样本的联合概率重写为

<!--en:25dea61b-->
通过事件 $S, N_1, \ldots, N_K$ 近似条件概率：

<!--en:dbd1bee6-->
分别用 $i_t$ 和 $h_k$ 表示文本序列在时间步 $t$ 处的词 $w^{(t)}$ 和噪声词 $w_k$ 的索引。:eqref:`eq-negative-sample-conditional-prob` 中关于条件概率的对数损失为：

<!--en:d36990a2-->
我们可以看到，现在每个训练步的梯度计算成本与词表大小无关，而是线性依赖于 $K$。当将超参数 $K$ 设置为较小的值时，在负采样的每个训练步处的梯度的计算成本较小。

<!--en:cf261c73-->
## 分层 Softmax

<!--en:7c679879-->
作为另一种近似训练方法，*分层 softmax*（hierarchical softmax）使用二叉树（:numref:`fig_hi_softmax` 所示的数据结构），其中树的每个叶节点表示词典 $\mathcal{V}$ 中的一个词。

<!--en:5dbccae5-->
![用于近似训练的分层 softmax，其中树的每个叶节点表示词典中的一个词。](../img/hi-softmax.svg)

<!--en:640acf18-->
用 $L(w)$ 表示二叉树中从根节点到代表词 $w$ 的叶节点路径上的节点数（含首尾两端）。设 $n(w,j)$ 为该路径上的 $j^\textrm{th}$ 节点，其上下文词向量为 $\mathbf{u}_{n(w, j)}$。例如在 :numref:`fig_hi_softmax` 中，$L(w_3) = 4$。分层 softmax 将 :eqref:`eq_skip-gram-softmax` 中的条件概率近似为

<!--en:0590ebb1-->
其中函数 $\sigma$ 由 :eqref:`eq_sigma-f` 定义，$\textrm{leftChild}(n)$ 表示节点 $n$ 的左子节点：若 $x$ 为真，则 $[\![x]\!] = 1$；否则 $[\![x]\!] = -1$。

<!--en:873ecc0f-->
为了说明，让我们计算 :numref:`fig_hi_softmax` 中给定词 $w_c$ 生成词 $w_3$ 的条件概率。这需要 $w_c$ 的词向量 $\mathbf{v}_c$ 和从根到 $w_3$ 的路径（:numref:`fig_hi_softmax` 中加粗的路径）上的非叶节点向量之间的点积，该路径依次向左、向右和向左遍历：

<!--en:17f9d406-->
由于 $\sigma(x)+\sigma(-x) = 1$，给定任意词 $w_c$ 时生成词典 $\mathcal{V}$ 中所有词的条件概率之和恒等于 1：

<!--en:554f971c-->
得益于二叉树结构，$L(w_o)-1$ 的数量级为 $O(\textrm{log}_2|\mathcal{V}|)$。因此当词表大小 $\mathcal{V}$ 很大时，使用分层 softmax 在每个训练步的计算开销相比不做近似训练显著降低。

<!--en:30ac03ff-->
## 小结

<!--en:8382200c-->
* 负采样通过考虑相互独立的事件来构造损失函数，这些事件同时涉及正例和负例。训练的计算量与每一步的噪声词数成线性关系。

<!--en:ff280b66-->
* 分层 softmax 使用二叉树中从根节点到叶节点的路径构造损失函数。训练的计算成本取决于词表大小的对数。

<!--en:2294243a-->
## 练习

<!--en:f61faf43-->
1. 在负采样中可以如何采样噪声词？

<!--en:e0bef6a1-->
1. 验证 :eqref:`eq_hi-softmax-sum-one` 成立。

<!--en:81fba1f5-->
1. 如何分别使用负采样和分层 softmax 训练连续词袋模型？

<!--en:af88962c-->
1. 对中心词 $w_c$、上下文词 $w_o$ 以及噪声词 $w_{h_1}, \ldots, w_{h_K}$，负采样损失为 $\ell = -\log \sigma(\mathbf{u}_o^\top \mathbf{v}_c) - \sum_{k=1}^K \log \sigma(-\mathbf{u}_{h_k}^\top \mathbf{v}_c)$。
    1. 证明 $\sigma'(x) = \sigma(x)(1 - \sigma(x))$，且 $\log \sigma(x)$ 的导数为 $1 - \sigma(x)$。
    1. 假设这 $K$ 个噪声词互不相同且均不等于 $w_o$，推导 $\partial \ell / \partial \mathbf{v}_c$、$\partial \ell / \partial \mathbf{u}_o$ 与 $\partial \ell / \partial \mathbf{u}_{h_k}$。用 $K$ 和维度 $d$ 表示：共有多少个词向量会收到非零梯度？计算全部这些梯度需要多少次运算？
    1. 若某个词 $w$ 在噪声词中被重复抽中多次，推导 $\partial \ell / \partial \mathbf{u}_w$。

   *改编自 Stanford CS224N [作业 2](https://web.stanford.edu/class/archive/cs/cs224n/cs224n.1214/assignments/a2.pdf) 第 1(e)–1(g) 题。*

<!--en:b481842e-->
1. 负采样拟合的并不是 :eqref:`eq_skip-gram-softmax` 的条件概率。为了看清它实际拟合的目标，设 $n_{co}$ 为语料库中词 $w_o$ 出现在中心词 $w_c$ 上下文窗口内的次数，记 $n_c = \sum_o n_{co}$、$n_o = \sum_c n_{co}$，并令 $D = \sum_{c, o} n_{co}$ 为（中心词，上下文词）配对总数。将每对词的内积 $x = \mathbf{u}_o^\top \mathbf{v}_c$ 视为独立自由参数。
    1. 证明语料库上期望损失中依赖于 $x$ 的项为 $n_{co} \log(1 + e^{-x}) + K n_c P(w_o) \log(1 + e^{x})$，且它在 $x^\star = \log \left(n_{co} / (K n_c P(w_o))\right)$ 处取得极小值。
    1. 取噪声分布为 $P(w_o) = n_o / D$，证明 $x^\star$ 等于逐点互信息 $\log \left(n_{co} D / (n_c n_o)\right)$ 减去 $\log K$ :cite:`Levy.Goldberg.2014`。
    1. 对从未共现过的两个词，$x^\star$ 是多少？解释为什么实际训练出的点积依然保持有限。

<!--en:ad7a18fd-->
[讨论](https://d2l.discourse.group/t/382)
