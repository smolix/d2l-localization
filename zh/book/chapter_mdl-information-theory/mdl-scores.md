<!--en:49cd66f0-->
# 基于分数的比较

<!--en:f73ee0d3-->
softmax 层将十个对数几率取指数再除以它们的总和就能转化为概率，几乎没有人会多想那个求和。现在想象让神经网络不只给十个类别打分，而是给每一个可能的输入打分。按惯例把符号反过来：网络输出一个能量 $E(\mathbf{x})$，对合理输入取低值（对数几率高的地方）、对不合理输入取高值，从而定义正比于 $\tilde{q}(\mathbf{x}) = e^{-E(\mathbf{x})}$ 的密度。对十个类别的求和于是变成了遍及所有可能输入的积分 $Z = \int \tilde{q}(\mathbf{x})\, d\mathbf{x}$，在高维空间中它完全难以计算。这类*能量模型*（energy-based model）能告诉我们一个输入相对于另一个有多合理，却无法给出它的真实概率。

<!--en:8b06a213-->
此前发展的任何一种分布比较度量都无法应对这种情形。最大似然需要归一化密度 $q = \tilde{q}/Z$。基于样本的方法——无论是评判器（:numref:`sec_mdl-f-gan-dual`）、核函数还是传输计划（:numref:`sec_mdl-test-functions-transport`）——虽然绕开了 $Z$，但都需要从模型中采样，而能量函数并不会直接吐出样本。每个样本都必须靠漫长的随机游走，朝低能量方向迈出许多带噪声的小步来生成，且每一步都需要穿过网络求一次梯度（:numref:`sec_mdl-langevin-sampling`）。

<!--en:cd2e061c-->
不过，计算单次梯度非常便宜：只需一次反向传播，而事实证明这正是我们所需要的全部。$\log \tilde{q}$ 关于输入 $\mathbf{x}$ 的梯度度量了对数密度的斜率，并彻底消去了 $Z$，因为常数的斜率为零。这个梯度称为*分数*（score），本节我们仅凭分数来比较分布。两个分数之间的均方误差给出分数匹配（score matching）的目标函数，它是扩散模型（:numref:`chap_diffusion`）的基石。然而比较斜率伴随一个重要的盲区，每个训练基于分数模型的人都应了解：因为斜率纯粹是局部的，它看不出概率质量如何在相距甚远的众数之间分配。我们将定量度量它究竟有多“盲”。

<!--en:41157235-->
与前几节一样，$P$ 表示数据分布（我们只能通过样本观测它），$Q$ 表示模型（现在我们只知道它的分数 $s_Q$）。我们提出两个核心问题：斜率之差能告诉我们两个分布的什么信息（又漏掉了什么）？以及当数据只是有限个点、本身没有斜率时，我们究竟如何比较斜率？:numref:`sec_mdl-score-matching` 正是建立在这两个答案之上。我们还会探讨第三个问题——如何检验一组样本是否来自一个无法采样的模型（初读时可跳过）。最后，我们将本章所有的比较度量汇总成一张训练目标对照表与实用选型指南。

<!--en:3ff466c4-->
我们的贯穿算例是一维高斯分布与二分量高斯混合。先写三个小辅助函数：`log_components` 与 `log_mix` 通过提出最大项来数值稳定地计算高斯混合的对数密度，防止尾部下溢（:numref:`subsec_mdl-stable-softmax`）；`kl` 在网格上以奈特为单位计算两个密度间的 KL 散度。

<!--en:dce25bcd-->
## 分数与 Fisher 散度

<!--en:c442c349-->
### 分数

<!--en:c7d0ebac-->
在空间中的每一点，分数回答一个简单的几何问题：密度朝哪个方向上升，有多陡峭？形式上，对于具有可微密度 $p$ 的分布 $P$，**分数**（score）是对数密度*关于数据点*的梯度：

<!--en:1d394a27-->
切勿将其与经典统计学混淆，在那里“得分”（score）指对数似然关于*参数*的梯度（:numref:`sec_mdl-maximum_likelihood`）；这里我们对 $\mathbf{x}$ 求导。对一维高斯 $\mathcal{N}(\mu, \sigma^2)$，分数简洁地为

<!--en:1573d98d-->
它就像一根劲度系数为 $1/\sigma^2$ 的弹簧，把 $x$ 拉回均值 $\mu$。对混合分布 $p = \sum_k w_k\, p_k$，链式法则给出 $s(x) = \sum_k r_k(x)\, s_k(x)$，其中 $r_k(x) = w_k p_k(x) / p(x)$ 是 $x$ 来自第 $k$ 个分量的后验概率，即*响应度*（responsibility）。因此每个点感受到的是各分量弹簧的加权组合：在任一众数附近，该众数的响应度接近 $1$，点几乎只受该众数弹簧的牵引；沿着众数间的山谷，响应度平滑地将控制权从一个吸引子移交到下一个，如 :numref:`fig_mdl-score-field` 所示。下面直接实现这一公式，并在对数空间计算响应度以确保数值稳定。

<!--en:9dfb0f56-->
![二分量高斯混合的分数场。箭头表示对数密度的梯度：在每个众数附近，分数场像弹簧一样把点拉向该众数的均值；沿着众数间的山谷，响应度把点从一个吸引子移交到另一个。底层叠加了密度等高线作为参考。](../img/mdl-it-score-field.svg)

<!--en:dc3df66e-->
分数对能量模型如此有用，是因为它无视任何归一化常数。若 $q(\mathbf{x}) = \tilde{q}(\mathbf{x}) / Z$，则

<!--en:b6ee908d-->
因为 $Z$ 不依赖于 $\mathbf{x}$。例如，未归一化四次密度 $\tilde{q}(x) = e^{-x^4/4}$ 的分数为 $-x^3$，我们可以在任意点求值而根本不必知道 $Z \approx 2.56$。

<!--en:da560fc6-->
### Fisher 散度

<!--en:7986d107-->
既然分数消去了 $Z$，任何基于分数构造的比较度量都直接适用于未归一化模型。最自然的选择是两个分数场在数据分布下的平均平方差，称为 **Fisher 散度**（Fisher divergence）：

<!--en:7fd99530-->
显然 $D_{\textrm{F}}(P\|Q) \geq 0$，而且只要两个密度在同一连通区域上严格为正，它就是真正的散度，即零当且仅当 $P = Q$（:numref:`sec_mdl-what-is-a-divergence`）。在连通区域上，分数相等迫使 $\log p - \log q$ 为常数，而两个密度积分都必须为 $1$ 迫使该常数为零。

<!--en:878951da-->
比较两个高斯分布揭示了 Fisher 散度与 KL 散度之间的一项重要差异。当两个分布方差同为 $\sigma^2$、均值相距 $\Delta$ 时，它们的分数在每个 $x$ 处相差常数 $\Delta/\sigma^2$，于是

<!--en:66024ad3-->
其中后式来自 :numref:`sec_mdl-information_theory` 的高斯 KL 公式。当 $\sigma = 1$ 时两者数值相等。现在将坐标 $x$ 放大 $2$ 倍（$\Delta$ 与 $\sigma$ 同时翻倍）：KL 散度纹丝不动，Fisher 散度却跌至原先的四分之一。不同于无量纲（以奈特计）的 KL 散度，Fisher 散度带有 $1/x^2$ 的量纲——平方斜率理应如此。因此它的数值取决于数据的缩放尺度：一个数据集上的分数匹配损失不能直接与另一个数据集上的损失相比，也不能解读为奈特编码预算。练习 :exref:`ex_mdl-divergences-distances-fisher-stein`a 推导了方差不等的情形。

<!--en:2ed2c400-->
### 遥远众数的混合权重

<!--en:042641f7-->
:eqref:`eq_mdl-fisher-div-def` 中的期望是在数据分布 $P$ 下对斜率之差取平均。当数据具有多个相距甚远的众数时，这两项要素会糟糕地碰撞。考虑由完全相同的高斯分量构成、但互换了混合权重的两个混合分布：

<!--en:295c480a-->
作为分布，这两个混合相距甚远。一旦两个众数充分分离，无论 $m$ 有多大，它们的 KL 散度都趋近于离散权重向量 $(0.7, 0.3)$ 与 $(0.3, 0.7)$ 的 KL 散度，即 $0.7 \log\tfrac{7}{3} + 0.3 \log\tfrac{3}{7} = 0.339$ 奈特。

<!--en:d273abe4-->
然而，它们的分数却几乎毫无差别。在任一众数附近，该众数的响应度在*两个*混合中都接近 $1$，因此两个分数场都退化为该众数自身的弹簧。显式地（如练习 :exref:`ex_mdl-divergences-distances-score-blindness`b 所推导），$P_w$ 的分数为

<!--en:a8f5547d-->
该表达式在极左侧表现如弹簧 $-(x + m)$，在极右侧表现如弹簧 $-(x - m)$，并在 $x = c_w/m$ 附近过渡。注意混合权重 $w$ *仅仅*通过这一过渡点的位置进入公式。当 $m = 5$ 时，过渡点在 $w = 0.7$ 时位于 $x = 0.085$、在 $w = 0.3$ 时位于 $x = -0.085$，正好落在两众数之间空荡荡的山谷正中，那里的密度仅有 $e^{-m^2/2}/\sqrt{2\pi} \approx 1.5 \times 10^{-6}$。数据几乎从不造访两个分数唯一出现分歧的地方。让我们随着 $m$ 增大用数值求积计算两种散度：我们预期 KL 散度稳在 $0.339$ 奈特附近，而 Fisher 散度大致按 $e^{-m^2/2}$ 坍缩。

<!--en:affe2025-->
正如预期，KL 散度稳定在 $0.339$ 奈特，而 Fisher 散度暴跌超过四个数量级，从约 $0.1$ 跌到约 $4 \times 10^{-6}$。在 $m = 5$ 处，其量级为 $e^{-m^2/2} = e^{-12.5} \approx 4 \times 10^{-6}$，与空谷预测严丝合缝。纯粹由分数构成的损失看不出概率质量如何在遥远众数间分配。这正是我们前面强调*连通*区域的原因：在两个互不连通的区域上，相同的分数允许 $\log p - \log q$ 在各自区域取不同的常数。结果，通过最小化 Fisher 散度训练的模型可能把每个众数的位置与形状都学得丝毫不差，却在数据占 $70\%$ 的地方只放了 $30\%$ 的质量 :cite:`Wenliang.Kanagawa.2020`。

<!--en:49f4f657-->
幸运的是，加噪声能填平山谷。若对两个混合都加上标准差为 $2$ 的独立高斯噪声，每个分量的方差从 $1$ 增至 $5$。原本相距十个标准差的众数现在只相距 $4.5$ 个标准差，把山谷密度从 $1.5 \times 10^{-6}$ 抬高到约 $0.015$。如今数据真的会造访两个分数分歧的区域（练习 :exref:`ex_mdl-divergences-distances-score-blindness`c 定量计算了这一收益）。这正是扩散模型在匹配分数前先在多尺度噪声下扰动数据的一大原因；:numref:`sec_diffusion-denoising` 在训练好的神经网络上实测了这一盲区。

<!--en:bff47777-->
## Stein 恒等式

<!--en:368973b1-->
Fisher 散度面临第二个更直接的障碍：它依赖于数据分布的分数 $s_P$，但我们只把数据观测为样本，有限个点没有斜率。为了看清 $s_P$ 出现在哪里，在一维下展开平方：

<!--en:b9f2fff3-->
第三项是模型所提供函数在数据下的期望，可以直接从样本估计。第一项完全不依赖于 $Q$，在拟合或排序模型时是无关常数。所有麻烦都在中间的交叉项里，未知的数据分数与模型分数相乘。令人惊叹的是，每个光滑密度都满足的一条恒等式可以彻底消去这个交叉项。我们先在一维密度上陈述并证明它，随后两次派它上场：第一次用于数据分布以消去交叉项，第二次用于模型分布以检验样本是否来自 $Q$。

<!--en:a09f87b1-->
**命题（Stein 恒等式）**。 *设 $p > 0$ 是 $\mathbb{R}$ 上具有分数 $s = (\log p)'$ 的可微密度，$g$ 可微且满足 $x \to \pm\infty$ 时 $g(x)\, p(x) \to 0$、$\mathbb{E}_p|g'| < \infty$ 以及 $\mathbb{E}_p|g\, s| < \infty$。则*

<!--en:6c7530d9-->
**证明**。 由定义 $s = p'/p$，即 $p' = s\, p$。分部积分（:numref:`subsec_mdl-integration-by-parts`）给出

<!--en:dc2395f0-->
其中边界项消失，且由对 $g$ 的假设两个积分均收敛。$\blacksquare$

<!--en:d294f4e4-->
对标准正态分布，$s(x) = -x$，Stein 恒等式写作 $\mathbb{E}[g'(X)] = \mathbb{E}[X g(X)]$。例如取 $g(x) = x$ 立刻得出 $\mathbb{E}[X^2] = 1$。这一高斯特例即 Stein 引理 :cite:`Stein.1981`，一般形式归功于 :cite:`Stein.1986`。该恒等式如此强大，是因为它把关于斜率的知识转化为了关于期望的等式，而期望正是样本可以估计的。

<!--en:22b6e53e-->
### 分数匹配

<!--en:918639eb-->
假设数据分布 $P$ 具有光滑密度，尽管我们只能看到它的样本。对 $P$（取 $s = s_P$）应用 Stein 恒等式，并选取模型分数作为检验函数（$g = s_Q$），得 $\mathbb{E}_P[s_Q' + s_Q\, s_P] = 0$。于是 :eqref:`eq_mdl-fisher-expanded` 中的交叉项变为 $-\mathbb{E}_P[s_Q']$，彻底消去了 $s_P$：

<!--en:3aa239e1-->
分部积分把导数从没有导数的数据身上挪到了模型身上。由于末尾项 $\tfrac{1}{2}\mathbb{E}_P[s_P^2]$ 对所有模型相同，最小化 Fisher 散度等价于最小化第一个期望：只需在数据点上对模型自身提供的量取平均，既不需要 $Z$ 也不需要 $s_P$。这一过程称为*分数匹配*（score matching）；:citet:`Hyvarinen.2005` 专门为拟合未归一化模型引入了它，并在自然图像块上进行了演示。

<!--en:1617dc64-->
:numref:`sec_mdl-fisher-divergence` 中的未归一化四次密度展示了它在实践中多么利落。通过 $\tilde{q}_\theta(x) = e^{-\theta x^4/4}$ 引入尺度参数 $\theta > 0$，得 $s_Q(x) = -\theta x^3$ 与 $s_Q'(x) = -3\theta x^2$。用横线表示数据上的样本平均，:eqref:`eq_mdl-score-matching-line` 中依赖模型的部分就由关于 $\theta$ 的简单二次函数估计：

<!--en:43290b1d-->
只需两个样本矩就能拟合出参数，全程无需对 $e^{-\theta x^4/4}$ 积分。最大似然需要 $Z(\theta)$ 并导出不同的估计量（练习 :exref:`ex_mdl-scores-unnormalized-quartic`），不过对高斯模型两者完全一致（练习 :exref:`ex_mdl-scores-gaussian-score-matching`）。

<!--en:bbe7e83e-->
在一维中，$s_Q'$ 只是多求一次导数。然而在 $\mathbb{R}^n$ 中，它变成 雅可比矩阵的迹——$n$ 个二阶导数（每个坐标一个）之和——把计算分数所需的单次反向传播变成了 $n$ 次反向传播，对图像而言代价过高。:numref:`sec_mdl-score-matching` 将分数匹配推广到 $\mathbb{R}^n$，展示向数据加噪声如何避免计算这些二阶导数，并由此推导出扩散模型的训练损失。

<!--en:614d41d7-->
### 面向样本的检验

<!--en:ce40aaaa-->
Stein 恒等式也能反向使用：用来检验给定样本是否来自模型 $Q$。将其应用于模型本身，恒等式表明对任意有效检验函数 $g$，量 $g' + g\, s_Q$ 在 $Q$ 下的均值为零。将 $g$ 映射到 $g' + g\, s_Q$ 的线性算子称为 $Q$ 的 *Stein 算子*（Stein operator）。若对某个 $g$，$g' + g\, s_Q$ 的样本平均远离零，我们就有了样本并非采自 $Q$ 的证据。注意这项检验只需在样本点处计算模型分数，既不需要归一化常数 $Z$，也不需要从模型采样。

<!--en:081a9594-->
单个检验函数能抓出多少问题？设模型为 $Q = \mathcal{N}(0, 1)$，其分数为 $-x$，因此 Stein 算子将 $g$ 映为 $g'(x) - x\, g(x)$。选 $g(x) = 1$ 得 $-x$，检验样本均值；选 $g(x) = x$ 得 $1 - x^2$，将二阶矩与 $1$ 核对。作为第三个没有简单矩解释的选择，试试 $g(x) = \sin x$。下面我们从三个信源各抽 $200{,}000$ 个点——真实模型 $\mathcal{N}(0, 1)$、平移分布 $\mathcal{N}(0.5, 1)$ 与加宽分布 $\mathcal{N}(0, 4)$——并打印每个检验平均及其标准误。仅由前两阶矩，我们预期平移样本给出 $-0.5$ 和 $1 - 1.25 = -0.25$，加宽样本给出 $0$ 和 $1 - 4 = -3$。

<!--en:a620ead4-->
在模型自身的样本上，每个平均值都落在零的几个标准误之内。三个检验函数全都轻易抓住了平移样本，分别报告约 $-0.50$、$-0.25$ 和 $-0.15$。加宽样本则截然不同：由于其均值仍为零，$g = 1$ 报告接近零的值（百分之一左右），彻底漏掉了四倍的方差错误。只有 $g(x) = x$（约 $-3$）与 $g(x) = \sin x$（约 $-0.4$）发出了失配警报。任何单个检验函数只探测样本的某一个侧面，而错误的分布很容易在这一侧面上与模型吻合。

<!--en:ac982d5e-->
为了看清为何 $g = 1$ 能抓出平移却漏掉方差，注意任何光滑数据分布 $P$ 都满足自身的 Stein 恒等式 $\mathbb{E}_P[g'] = -\mathbb{E}_P[g\, s_P]$。将其代入模型的 Stein 期望得

<!--en:191998b9-->
因此，检验平均不过是以 $g$ 加权的两个分数之差。对平移样本，该分数差是常数 $-x + (x - 0.5) = -0.5$，$g = 1$ 将其完整捕获。对加宽样本，分数差是 $-x + x/4 = -\tfrac{3}{4}x$，一个奇函数，它在任意对称密度下乘以 $g = 1$ 积分皆为零。没有任何单个检验函数能与所有可能的分数差相关。

<!--en:1e159305-->
## 核化 Stein 差异

<!--en:c89a8cd4-->
既然单个检验函数只能检查一项性质，我们不妨效仿 :numref:`sec_mdl-ipm-mmd` 为最大均值差异（MMD）所做的那样：一次性在整族函数——再生核特征空间单位球内的所有函数——上执行检验，并取最大违背量。令人称奇的是，这一在无穷多个检验函数上取的上确界，再一次坍缩为只需在数据点对上计算核函数的闭式表达式。

<!--en:a463be8a-->
记 $\mathcal{A}_Q$ 为 $Q$ 的 Stein 算子，定义为 $(\mathcal{A}_Q g)(x) = g'(x) + s_Q(x)\, g(x)$。Stein 恒等式表明 $\mathbb{E}_Q[\mathcal{A}_Q g] = 0$，因此我们用 $\sup_g \mathbb{E}_P[\mathcal{A}_Q g]$ 度量 $P$ 违背模型恒等式的严重程度。

<!--en:6511f9b5-->
考虑形如 $g(x) = \langle \mathbf{w}, \boldsymbol{\varphi}(x) \rangle$（特征映射为 $\boldsymbol{\varphi}$，$\|\mathbf{w}\| \leq 1$）的检验函数。由线性性，Stein 算子直接作用在特征上：$(\mathcal{A}_Q g)(x) = \langle \mathbf{w}, \boldsymbol{\psi}(x) \rangle$，其中 $\boldsymbol{\psi} = \boldsymbol{\varphi}' + s_Q\, \boldsymbol{\varphi}$。由 柯西–施瓦茨不等式，$\langle \mathbf{w}, \mathbb{E}_P[\boldsymbol{\psi}] \rangle$ 在单位球上的上确界正是 $\big\| \mathbb{E}_P[\boldsymbol{\psi}] \big\|$。对该范数平方，得两个独立样本 $x, x' \sim P$ 下的 $\mathbb{E}\langle \boldsymbol{\psi}(x), \boldsymbol{\psi}(x') \rangle$。展开内积得到四项，每一项都可用核函数 $k(x, x') = \langle \boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x') \rangle$ 及其偏导数表示：

<!--en:ce6796b7-->
将这四项连同分数权重合并，即定义 $Q$ 的 **Stein 核**（Stein kernel）：

<!--en:331c1efb-->
平方**核化 Stein 差异**（kernel Stein discrepancy，KSD）于是定义为 Stein 核在来自数据的两个独立样本上的期望：

<!--en:5ff25df0-->
因为这一期望只依赖于 $P$，来自 $P$ 的样本 $x_1, \ldots, x_N$ 直接给出无偏估计量

<!--en:188f3662-->
即与 MMD 相同的非对角点对平均。在统计学中，这种在互异元组上的平均称为 U-统计量，下面函数名 `ksd2_ustat` 正源于此。

<!--en:c96d0938-->
为了看清 KSD 究竟度量什么，对 $\boldsymbol{\varphi}$ 的每个分量应用 :eqref:`eq_mdl-stein-score-diff`，得 $\mathbb{E}_P[\boldsymbol{\psi}] = \mathbb{E}_P[(s_Q - s_P)\, \boldsymbol{\varphi}]$，对范数平方即得

<!--en:3d84ef59-->
因此，KSD 是 Fisher 散度 $D_{\textrm{F}}(P\|Q)$ 的核平滑表亲：它不再在每个点单独对分数差求平方，而是以 $k(x, x')$ 为权对数据点对的分数差作乘积平均。遗憾的是，这意味着 KSD 继承了众数权重盲区，且问题更加严重。对于 :numref:`sec_mdl-fisher-divergence` 中相距甚远的混合分布，如今点对中的*两个*点必须同时落入分数分歧的空谷中，因此 $\mathrm{KSD}^2$ 大致按 $e^{-m^2}$ 衰减，即 Fisher 散度衰减速率的平方（练习 :exref:`ex_mdl-divergences-distances-score-blindness`e）。

<!--en:34dee076-->
当两个分数都已知时，:eqref:`eq_mdl-ksd-score-diff` 让我们能精确预测总体值。设数据为 $P = \mathcal{N}(0, 1)$，对照三个候选模型进行检验。对照真实模型 $\mathcal{N}(0, 1)$，分数差为零，因此 $\mathrm{KSD}^2 = 0$。对照平移模型 $\mathcal{N}(1, 1)$，分数差处处为 $-(x - 1) - (-x) = 1$，因此 $\mathrm{KSD}^2 = \mathbb{E}[k(X, X')]$。对长度尺度为 $\ell$ 的 RBF 核 $k(x, x') = e^{-(x - x')^2/(2\ell^2)}$，这正是我们在 :numref:`sec_mdl-ipm-mmd` 中见过的高斯积分：因 $X - X' \sim \mathcal{N}(0, 2)$，该期望等于 $(1 + 2/\ell^2)^{-1/2}$，在 $\ell = 1$ 时给出 $\mathrm{KSD}^2 = 1/\sqrt{3} \approx 0.577$。

<!--en:f2600f95-->
第三个候选是 :numref:`sec_mdl-fisher-divergence` 中的未归一化四次密度 $\tilde{q}(x) = e^{-x^4/4}$，我们始终无需其归一化常数。它的分数为 $-x^3$，使分数差为 $x - x^3$；由此在 :eqref:`eq_mdl-ksd-score-diff` 中得到的二重积分没有初等闭式解，因此下面的 `ksd2_population` 在网格上用数值求积计算它（在这里能够这样做，仅仅因为我们知道这一合成基准的真实数据密度）。

<!--en:b5a7cbf1-->
对一维 RBF 核，:eqref:`eq_mdl-stein-kernel` 中的导数分别为 $\partial_{x'} k = \frac{x - x'}{\ell^2}\, k$、$\partial_x k = -\frac{x - x'}{\ell^2}\, k$ 以及 $\partial_x \partial_{x'} k = \big(\frac{1}{\ell^2} - \frac{(x - x')^2}{\ell^4}\big)\, k$。在下面的代码中，`dk_dy` 是关于第二个参数的导数，`kappa` 存储数值矩阵 $k_Q(x_i, x_j)$。我们用来自 $\mathcal{N}(0, 1)$ 的单组 $2{,}000$ 个点样本检验全部三个模型，传给 `ksd2_ustat` 的仅仅是每个模型的分数函数。

<!--en:a1b6bdd1-->
对照真实模型时，估计值落在零附近千分之几以内（甚至可能略微为负，正如任何零的无偏估计量那样）。对照平移模型时，它落在我们预测的 $1/\sqrt{3} \approx 0.58$ 附近，通常误差在 $0.1$ 左右。对照四次模型时，它达到零点几，明显远离零：此处总体值为 $0.32$，但单次抽样很容易偏离 $0.1$ 或更多，因为三次分数 $-x^3$ 在尾部增长极快，让少数极端点主导了平均值。

<!--en:2c6f510f-->
注意在全部三次检验中，唯一改变的只有分数函数。数据样本固定不变，我们从未从任何模型中采样，且四次密度的归一化常数 $Z \approx 2.56$ 从未在代码中出现。

<!--en:5ecc251f-->
配合 RBF 核时，总体值为零是可信的：在分数满足温和正则条件的光滑数据密度上，$\mathrm{KSD}^2(P, Q) = 0$ 当且仅当 $P = Q$ :cite:`Liu.Lee.Jordan.2016,Chwialkowski.Strathmann.Gretton.2016`。不过我们的双混合算例仍是一记有益的警钟：“理论上非零”并不妨碍相距甚远的分布之间的数值小到微乎其微。

<!--en:b6703a37-->
将 KSD 推广到 $\mathbb{R}^n$ 只需调整记号：$g$ 变为向量场，Stein 算子变为 $s_Q^\top g + \nabla \cdot g$，:eqref:`eq_mdl-stein-kernel` 中的标量乘积变为向量内积，最后一项变为 $\sum_i \partial_{x_i} \partial_{x'_i} k$。实践中，KSD 用作未归一化模型的拟合优度检验以及 MCMC 采样器的诊断工具。将 Stein 算子直接作用于核函数本身还给出一种将粒子确定性推向 $Q$ 的更新方向，即 Stein 变分梯度下降算法 :cite:`Liu.Wang.2016`。本书的训练目标中没有直接使用 KSD 的情形。

<!--en:5598e5d6-->
## 训练目标及其对应的散度

<!--en:0e658cf2-->
在前两节中我们建立了分布比较的三大主要家族，本节又补充了两种基于分数的比较。:numref:`fig_mdl-divergence-taxonomy` 勾勒出三大家族及其共享的成员。图中未画出位于三大家族之外的 Fisher 散度，也未画出 KSD：尽管 KSD 具有积分概率度量（检验函数上的上确界）的形式，但它的检验函数类依赖于模型分数，因此随 $Q$ 而变。

<!--en:4a9da3c7-->
![密度比、检验函数与最优传输三大家族及其共享成员。f-散度对密度比的凸函数取平均，积分概率度量在一类检验函数上最大化均值差，最优传输距离度量搬运质量的最小代价。全变差同时属于前两个家族，Wasserstein-1 同时属于后两个家族。（全变差也是对任意非零距离搬运均收费 1 的传输代价，为清晰起见图中略去。）带框名称为度量；JS 与平方 Hellinger 散度 $d_{\mathrm{H}}^2$ 是度量的平方。](../img/mdl-it-divergence-taxonomy.svg)

<!--en:e829a530-->
:numref:`tab_mdl-divergence-objectives` 整理了建立在这些比较度量之上的训练目标。对每个目标，表格列出它对模型与数据的要求，以及在精确期望的理想极限下（对对抗目标还假定评判器最优，即 :numref:`sec_mdl-f-gan-dual` 中用于区分真实与生成样本的辅助网络达到最优）所最小化的散度。第四列重温了开启 :numref:`sec_mdl-divergences-distances` 的诊断案例：数据集中在单点 $P = \delta_0$，模型样本位于相距 $d$ 的单点 $Q = \delta_d$。任何随 $d$ 变化而恒定的比较都会让此类模型得不到指向数据的梯度。

<!--en:bd444773-->
:按所需条件排序的训练目标，以及在平均精确且评判器最优时各自最小化的散度。“点质量”一列给出 $d \neq 0$ 时 $\delta_0$ 与 $\delta_d$ 的度量值；$f(0)$ 与 $f'(\infty)$ 分别是 $f(u)$ 在 $0$ 处的极限和 $f(u)/u$ 在无穷远处的极限，MMD 一行采用长度尺度为 $\ell$ 的 RBF 核。

<!--en:c72b02d4-->
| 目标所需条件 | 训练目标 | 对应散度 | 相距 $d$ 的两点质量 | 讨论章节 |

<!--en:3ea906a1-->
| 数据点处的模型密度 | 最大似然（自回归模型、归一化流） | 前向 KL | $\infty$ | :numref:`sec_mdl-fwd-vs-rev-kl` |

<!--en:fd75d82f-->
| 双方样本，经由评判器 | 原始 GAN | Jensen–Shannon | $\log 2$，常数 | :numref:`sec_mdl-f-gan-dual` |

<!--en:4dfeef84-->
| 双方样本，经由评判器 | f-GAN | 所选 $D_f$ | $f(0) + f'(\infty)$，常数 | :numref:`sec_mdl-f-gan-dual` |

<!--en:80bec6d6-->
| 双方样本，固定核无需评判器 | 矩匹配、双样本检验 | MMD | $\textrm{MMD}^2 = 2 - 2e^{-d^2/(2\ell^2)}$，超出数倍 $\ell$ 后趋平 | :numref:`sec_mdl-ipm-mmd` |

<!--en:0133a7ce-->
| 双方样本，1-Lipschitz 评判器 | WGAN | $W_1$ | $d$ | :numref:`sec_mdl-optimal-transport` |

<!--en:3fa382fe-->
| 模型样本、其处的模型密度、未归一化目标 | 变分推断、VAE 后验 | 反向 KL | $\infty$ | :numref:`sec_mdl-fwd-vs-rev-kl` |

<!--en:2f9d9a1f-->
| 模型分数、数据样本 | 分数匹配、扩散模型 | Fisher | 无定义（点质量无分数） | :numref:`sec_mdl-fisher-divergence` |

<!--en:dec8c23b-->
| 模型分数、数据样本 | 拟合优度检验、采样器质量评估 | KSD | 无定义（点质量无分数） | :numref:`sec_mdl-ksd` |

<!--en:d8ebabde-->
从上往下读，这张表就是一份实用选型指南，因为各行按模型所能提供的信息排序。只要你能计算模型的归一化密度，且在数据可能出现的任何地方它都保持为正，就用最大似然训练：前向 KL 只需要数据、给出无偏样本估计，并且惩罚遗漏任何数据众数。当模型只能生成样本时，你有三种选择。像 GAN（:numref:`sec_basic_gan`）那样训练学习型评判器，是针对图像等复杂数据的仅采样模型的标准方案，因为我们无法预先知道哪些特征能区分真实样本与生成样本；如今这类模型多是从扩散模型蒸馏出的一步生成器以及潜在空间自编码器的解码器。学习型评判器的缺点是估计出的散度向下偏置，且当模型远离数据时趋于平坦（:numref:`sec_mdl-f-gan-dual`）。最优 1-Lipschitz 评判器没有这种平坦区，因为 $W_1$ 在所有距离上都保持恒定斜率。不过，实际训练出的评判器未必表现得像理论最优解：在 :numref:`subsec_gan_objectives_separated_start` 的实验中，训练出的逻辑回归评判器在远处生成样本上仍有斜率，而受常见双侧梯度惩罚约束在单位斜率附近的 $W_1$ 评判器会带着生成器一路冲向数据甚至冲过头。固定核则完全省去训练第二个网络，在任意维度下都实现 $O(N^{-1/2})$ 估计误差（:numref:`sec_mdl-ipm-mmd`），非常适合双样本检验与样本评估；它通常作用在学得的特征上，因为固定核的 MMD 随原始数据维度升高而减弱，且梯度在几个长度尺度之外消失。

<!--en:e753139e-->
最后三行涵盖归一化常数未知的情形。当*目标*密度未归一化而*模型*同时提供样本与可计算密度（如变分推断）时，适用反向 KL，但有坍缩到单一众数的风险。当模型本身只通过分数获知时，Fisher 散度（借由分数匹配）是自然选择，前提是像扩散模型那样在多尺度上加噪声，以免丢失对遥远众数权重的视野（:numref:`sec_diffusion-denoising`）。

<!--en:1b972753-->
这张表告诉我们每个目标瞄准的是*哪一种*比较度量，却没有说明我们从有限数据中能多可靠地估计它。过去三节的每一种基于样本的估计量（评判器界、$\textrm{MMD}^2$ 和 $\mathrm{KSD}^2$）都存在估计误差，评判器界还额外向下偏置。接下来的两节将视角从比较两个分布转向度量两个随机变量之间的相依性：:numref:`sec_mdl-mutual-information` 用 KL 散度定义了一个变量能告诉我们关于另一个变量的多少信息，而 :numref:`sec_mdl-mi-estimation` 将追问一个含 $n$ 对样本的数据集究竟能证明多少相依性。

<!--en:30ac03ff-->
## 小结

<!--en:87f9b38d-->
即使模型的归一化常数难以计算，我们依然能通过它的分数——对数密度关于输入的梯度——将其与数据比较，因为求导会消去归一化常数。Fisher 散度对数据分数与模型分数的平方差取平均，而 Stein 恒等式通过一次分部积分消去未知的数据分数，导出分数匹配。然而由于分数纯粹是局部的，它看不出概率质量如何在遥远众数间分配：对相距十个标准差的两个混合分布，Fisher 散度跌至 $4 \times 10^{-6}$，而 KL 散度仍保持在 $0.339$ 奈特。转而将 Stein 恒等式用于模型本身则得到核化 Stein 差异，它仅用模型分数就能检验样本。归根结底，恰当的训练目标取决于你的模型能提供什么：归一化密度、样本，还是分数。

<!--en:2294243a-->
## 练习

<!--en:78cbd4ce-->
1. **Fisher 散度与 Stein 矩**。 回想 $\mathcal{N}(\mu, \sigma^2)$ 的分数为 $-(x - \mu)/\sigma^2$。
    1. 闭式计算 $\mathcal{N}(\mu_1, \sigma_1^2)$ 与 $\mathcal{N}(\mu_2, \sigma_2^2)$ 之间的 Fisher 散度 :eqref:`eq_mdl-fisher-div-def`，并验证方差相等时退化为 $(\mu_1 - \mu_2)^2 / (2\sigma^4)$。Fisher 散度是否对称？
    1. 对 $\mathcal{N}(0, 1)$ 与 $g(x) = x^k$ 应用 Stein 恒等式（:eqref:`eq_mdl-stein-identity`），推导递推式 $\mathbb{E}[X^{k+1}] = k\, \mathbb{E}[X^{k-1}]$，并据此计算 $\mathbb{E}[X^4]$ 与 $\mathbb{E}[X^6]$。对任意满足该恒等式条件的密度，取 $g(x) = 1$ 得到什么？
    1. 设 $\mathbb{R}$ 上的分布 $P$ 具有有限的各阶矩，且对每个多项式 $g$ 满足 $\mathbb{E}_P[g'(X) - X g(X)] = 0$。利用正态分布由其各阶矩唯一确定这一事实，解释为何 $P = \mathcal{N}(0, 1)$。现在取 $P(X = 1) = P(X = -1) = \tfrac{1}{2}$，证明它对每个次数不超过 $2$ 的多项式 $g$ 都满足该恒等式，却在 $g(x) = x^3$ 处失效。这对仅在固定次数以内多项式上检验 Stein 恒等式的拟合优度检验意味着什么？
   :exlabel:`ex_mdl-divergences-distances-fisher-stein`

<!--en:e45da74f-->
1. [code] **分数对混合权重的盲视**。 ● 设 $P_w = w\, \mathcal{N}(-m, 1) + (1 - w)\, \mathcal{N}(m, 1)$。
    1. 正文在 $m \in \{1, 3, 5\}$ 处计算了 $D_{\textrm{F}}(P_{0.7}\|P_{0.3})$ 与 $D_{\textrm{KL}}(P_{0.7}\|P_{0.3})$。将计算扩展至 $m \in \{1, \ldots, 6\}$。证明 KL 散度趋近于 $0.4 \log\tfrac{7}{3} \approx 0.339$，并通过将 $\log D_{\textrm{F}}$ 对 $m^2$ 拟合来确定 Fisher 散度的衰减速率。
    1. 从分量响应度推导分数公式 $s_w(x) = -x + m \tanh(m x - c_w)$。证明 $s_{0.7}$ 与 $s_{0.3}$ 在 $x = 0$ 处分歧最大（相差 $0.8\,m$），并将 $u = m x$ 代入 Fisher 散度积分，证明对大 $m$ 它按 $C\, m\, e^{-m^2/2}$ 缩放（其中 $C$ 仅依赖于权重）。与你在 (a) 中拟合的速率对比。这对分数匹配学得的混合权重意味着什么 :cite:`Wenliang.Kanagawa.2020`？
    1. 向两个混合的样本添加独立的 $\mathcal{N}(0, \sigma^2)$ 噪声，使每个分量变为 $\mathcal{N}(\pm m, 1 + \sigma^2)$。在 $m = 5$、$\sigma \in \{0, 0.5, 1, 2\}$ 处重复 (a)。加噪声如何影响两种散度？强噪声揭示混合权重却模糊每个众数的形状，弱噪声反之。为什么在多个噪声水平上同时匹配分数的模型能同时还原两者 :cite:`song2019generative`？
    1. 记 $P_t$ 与 $Q_t$ 为向两个分布同时添加独立 $\mathcal{N}(0, t)$ 噪声后的分布。对两个等方差 $\sigma^2$（加噪后升为 $\sigma^2 + t$）的高斯分布，由正文中的闭式公式验证 $\frac{d}{dt} D_{\textrm{KL}}(P_t\|Q_t) = -D_{\textrm{F}}(P_t\|Q_t)$。该恒等式对任意一对光滑密度均成立。在 $m = 5$ 与 $t \in \{1, 4, 9\}$ 处用有限差分对上述两个混合验证它，并得出 $D_{\textrm{KL}}(P\|Q) = \int_0^\infty D_{\textrm{F}}(P_t\|Q_t)\, dt$。在哪个噪声水平上 Fisher 散度最大？这一积分对于“在单一噪声水平上匹配分数”与“在所有噪声水平上匹配分数”有何启示 :cite:`Song.Durkan.Murray.ea.2021`？
    1. 核化 Stein 差异共享同一盲区。在网格上用数值求积、取 $\ell = 1$ 的 RBF 核与 $m \in \{1, 3, 5\}$ 计算两个混合的 :eqref:`eq_mdl-ksd-score-diff`，并与正文中的 Fisher 散度对比（在 $m = 5$ 处应得约 $10^{-11}$）。改造正文中的 `ksd2_population`，用 $P_{0.7}$ 替换 $\mathcal{N}(0, 1)$ 作为数据分布。点对中的两个点必须落在何处才能产生贡献？该区域相对于 $\ell$ 有多宽？由此推断 $\mathrm{KSD}^2$ 按 $e^{-m^2}$ 衰减。选择更小的长度尺度会有帮助吗？
   :exlabel:`ex_mdl-divergences-distances-score-blindness`

<!--en:55369b69-->
1. **高斯模型的分数匹配**。 设数据分布 $P$ 均值为 $a$、方差为 $v$，取模型 $Q = \mathcal{N}(\mu, \sigma^2)$，记 $J = \mathbb{E}_P\big[\tfrac{1}{2} s_Q^2 + s_Q'\big]$ 为 :eqref:`eq_mdl-score-matching-line` 中依赖模型的部分。
    1. 证明 $J = \big(v + (a - \mu)^2\big)/(2\sigma^4) - 1/\sigma^2$，并验证无论 $P$ 其余细节如何，它都在 $\mu = a$、$\sigma^2 = v$ 处取最小值。与最小化前向 KL 散度的高斯分布（:numref:`sec_mdl-fwd-vs-rev-kl`）对比。
    1. 在极小点处 $J = -1/(2v)$，因此从 $P$ 到其最优高斯近似的 Fisher 散度为 $\tfrac{1}{2}\big(\mathbb{E}_P[s_P^2] - 1/v\big)$。对 $P$ 与 $g(x) = x - a$ 应用 Stein 恒等式，再结合 柯西–施瓦茨不等式，证明 $\mathbb{E}_P[s_P^2] \geq 1/v$，等号成立当且仅当 $P$ 为高斯分布。在给定方差的所有密度中，哪一个具有最小的均方分数？
    1. 将模型重参数化为 $\tilde{q}_{\boldsymbol{\theta}}(x) = \exp(\theta_1 x + \theta_2 x^2)$。证明 $J$ 是 $\boldsymbol{\theta}$ 的二次函数，因此分数匹配化简为求解关于数据矩的两个线性方程。证明这对任意指数族模型 $\tilde{q}_{\boldsymbol{\theta}}(x) = \exp\big(\boldsymbol{\theta}^\top \boldsymbol{\phi}(x)\big)$ 同样成立。相比之下，最大似然需要计算什么？
   :exlabel:`ex_mdl-scores-gaussian-score-matching`

<!--en:cee36df1-->
1. [code] **未归一化四次密度**。 设 $\tilde{q}_\theta(x) = e^{-\theta x^4/4}$（$\theta > 0$）。
    1. 计算其分数。分别取 $g(x) = x$ 与 $g(x) = x^3$ 应用 Stein 恒等式，无需计算归一化常数即证明在该模型下 $\mathbb{E}[X^4] = 1/\theta$ 与 $\mathbb{E}[X^6] = (3/\theta)\, \mathbb{E}[X^2]$。用多项式 $g$ 的 Stein 恒等式也能确定 $\mathbb{E}[X^2]$ 吗？
    1. 正文推导出分数匹配估计量 $\hat\theta = 3\, \overline{x^2} / \overline{x^6}$（横线表示样本平均）。证明归一化常数按 $Z(\theta) = \theta^{-1/4} Z(1)$ 缩放，且最大似然给出 $\hat\theta = 1 / \overline{x^4}$。利用 (a) 说明尽管两者是数据的不同函数，在来自模型的大样本上都会收敛到真实 $\theta$。
    1. 若 $U$ 服从形状为 $\tfrac{1}{4}$、尺度为 $1$ 的 Gamma 分布，则带随机符号的 $(4U/\theta)^{1/4}$ 具有密度 $\tilde{q}_\theta / Z(\theta)$。在 $\theta = 1$ 处抽取 $1{,}000$ 个点，计算两个估计量并重复 $2{,}000$ 次。哪个估计量的标准差更小，小了多少倍？分数匹配为了避开 $Z$ 付出了什么代价？
    1. 现在假设数据服从标准正态分布（如 KSD 实验），因此任何四次模型都不精确。在大样本上，(b) 中的两个估计量分别收敛到 $3\, \mathbb{E}[X^2]/\mathbb{E}[X^6] = \tfrac{1}{5}$ 与 $1/\mathbb{E}[X^4] = \tfrac{1}{3}$。在两个拟合对应的分数处计算 `ksd2_population`，并找出使其最小的 $\theta$。三条准则选出了三个不同的四次模型。为何这并不矛盾？在什么条件下三者会一致？
   :exlabel:`ex_mdl-scores-unnormalized-quartic`

<!--en:d2666521-->
1. [code] **Stein 核的长度尺度**。 如 KSD 实验，设数据为 $P = \mathcal{N}(0, 1)$，采用长度尺度为 $\ell$ 的 RBF 核。
    1. 对模型 $\mathcal{N}(\mu, 1)$，利用 :eqref:`eq_mdl-ksd-score-diff` 证明 $\mathrm{KSD}^2 = \mu^2\, (1 + 2/\ell^2)^{-1/2}$。当 $\ell \to \infty$ 时极限是多少？哪一个单独的检验函数 $g$ 使 $\mathbb{E}_P[g' + g\, s_Q]$ 的平方等于同一极限？
    1. 对模型 $\mathcal{N}(0, 4)$（分数为 $-x/4$），证明 $\mathrm{KSD}^2 = \tfrac{9}{16}\, \ell\, (\ell^2 + 2)^{-3/2}$。（提示：用独立变量 $X + X'$ 与 $X - X'$ 改写 $X X'$。）证明该值在 $\ell = 1$（即数据的标准差）处最大，并在 $\ell \to \infty$ 时趋于零。用你在 (a) 中的答案解释这一极限。
    1. 在 $\ell \in \{0.25, 1, 4, 16\}$ 处用 `ksd2_population` 检验两个公式，并计算分数为 $-x^3$ 的四次模型对应的四个数值。为何没有任何单一长度尺度能对所有错误模型都最优？
   :exlabel:`ex_mdl-scores-ksd-length-scale`

<!--en:4932cba9-->
[讨论](https://d2l.discourse.group/t/36896)

<!--en:7f904fd4-->
基于分数的比较<br>**Stein 分数函数 · Fisher 散度 · 众数权重盲视 · Stein 恒等式 · 分数匹配 · KSD**

<!--en:a6c5f840-->
::: {.slide title="能量模型中难以计算的归一化常数"}

<!--en:3fdccfb8-->
[动机：未归一化密度]{.kicker}

<!--en:a701fe7c-->
**能量模型**（EBM）定义 $q_{\boldsymbol{\theta}}(\mathbf{x}) = e^{-E_{\boldsymbol{\theta}}(\mathbf{x})} / Z(\boldsymbol{\theta})$，归一化积分为 $Z(\boldsymbol{\theta}) = \int_{\mathbb{R}^n} e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}\,d\mathbf{x}$：

<!--en:f35d9090-->
- **为何 MLE 与 GAN 步履维艰**：MLE 需要难以计算的 $\nabla_{\boldsymbol{\theta}}\log Z(\boldsymbol{\theta})$，而 GAN/MMD/$W_1$ 需要昂贵的 朗之万 MCMC 从 $Q_{\boldsymbol{\theta}}$ 采样。

<!--en:dbba3c92-->
- **分数逃生口**：对输入 $\mathbf{x}$ 求导在单次反向传播中直接消去 $\log Z(\boldsymbol{\theta})$。

<!--en:23e30755-->
::: {.slide title="分数函数消去归一化常数 Z"}

<!--en:794f76ee-->
[对数密度梯度]{.kicker}

<!--en:e6efab76-->
在每一点 $\mathbf{x} \in \mathbb{R}^n$，**（Stein）分数**指向对数密度上升最陡的方向：

<!--en:a8626570-->
- **定义与 $Z$ 不变性**：因为 $\nabla_{\mathbf{x}} \log Z = \mathbf{0}$：
  $$s_Q(\mathbf{x}) = \nabla_{\mathbf{x}} \log q(\mathbf{x}) = -\nabla_{\mathbf{x}} E(\mathbf{x})$$

<!--en:7c9c5adf-->
- **高斯回复弹簧**：对 $\mathcal{N}(\mu, \sigma^2)$，$s(x) = -\frac{x - \mu}{\sigma^2}$ 以劲度 $1/\sigma^2$ 将 $x$ 拉向 $\mu$。

<!--en:7a8125e4-->
- **混合移交**：对 $p(x) = \sum_k w_k p_k(x)$，链式法则以后验响应度 $r_k(x) = \frac{w_k p_k(x)}{p(x)}$ 对各分量分数加权：
  $$s(x) = \sum_k r_k(x)\,s_k(x)$$

<!--en:bbcc9bcd-->
::: {.slide title="代码中的数值稳定混合分数"}

<!--en:46a9f8d2-->
[对数域响应度加权]{.kicker}

<!--en:1a7ce87f-->
减去最大对数分量 $c_{\max}(x)$ 可防止混合对数密度与分数在尾部下溢：

<!--en:c996815c-->
::: {.slide title="Fisher 散度比较分数场"}

<!--en:12d20ac4-->
[均方分数差异]{.kicker}

<!--en:cf26f38e-->
**Fisher 散度**度量数据分数 $s_P(\mathbf{x})$ 与模型分数 $s_Q(\mathbf{x})$ 之间在数据分布 $P$ 下的期望平方欧氏距离：

<!--en:a7ebf69b-->
- **连通支撑上的不可分辨同一性**：显然 $D_{\textrm{F}}(P \| Q) \ge 0$。若 $p$ 与 $q$ 在**连通**区域上严格为正且光滑，则 $s_P = s_Q$ $\implies$ $\nabla(\log p - \log q) = \mathbf{0}$ $\implies$ $p(\mathbf{x}) = c\,q(\mathbf{x})$，而 $\int p = \int q = 1$ 迫使 $c = 1$（$P = Q$）。

<!--en:bcc4d779-->
- **坐标尺度依赖性（$1/x^2$ 量纲对无量纲奈特）**：
  对相距 $\Delta = |\mu_1 - \mu_2|$ 的两个高斯 $\mathcal{N}(\mu_1, \sigma^2)$ 与 $\mathcal{N}(\mu_2, \sigma^2)$，分数差恒为 $\Delta/\sigma^2$，得：
  $$D_{\textrm{F}}(P \| Q) = \frac{\Delta^2}{2\sigma^4} \qquad \text{whereas} \qquad D_{\textrm{KL}}(P \| Q) = \frac{\Delta^2}{2\sigma^2}$$
  坐标缩放加倍（$x \mapsto 2x$）令 $D_{\textrm{KL}}$ 不变，却使 $D_{\textrm{F}}$ 除以 $4$。

<!--en:5f8a096b-->
::: {.slide title="分数比较的众数权重盲区"}

<!--en:834a24eb-->
[为何连通支撑至关重要]{.kicker}

<!--en:64837436-->
在间距 $m = 5$ 处比较 $P_w = w\,\mathcal{N}(-m, 1) + (1 - w)\,\mathcal{N}(m, 1)$ 的 $P_{0.7}$ 与 $P_{0.3}$：

<!--en:0fc406f6-->
- **两众数内部几乎相同**：在 $x \approx \pm m$ 附近，对 $w = 0.7$ 与 $w = 0.3$ 均有 $\tanh(\pm m^2 - c_w) \approx \pm 1$，因此 $s_{0.7}(x) \approx s_{0.3}(x) \approx -(x \mp m)$。

<!--en:b42f2d68-->
- **分歧藏在空谷中**：在 $x \approx 0$ 处 $p(0) \approx 1.5 \times 10^{-6}$，导致 $D_{\textrm{F}}(P_{0.7} \| P_{0.3}) \approx 4 \times 10^{-6} \approx 0$。

<!--en:d18390ab-->
::: {.slide title="度量 Fisher 散度的指数坍缩"}

<!--en:76c5b72d-->
[数值求积演示]{.kicker}

<!--en:49dbf667-->
随众数间距 $m$ 从 $1$ 增至 $5$，$D_{\textrm{KL}}(P_{0.7} \| P_{0.3})$ 收敛至离散权重散度 $0.7\ln\frac{7}{3} + 0.3\ln\frac{3}{7} = 0.339\text{ nats}$，而 $D_{\textrm{F}}(P_{0.7} \| P_{0.3})$ 坍缩四个数量级（$\sim e^{-m^2/2}$）：

<!--en:22456f9d-->
::: {.slide title="多尺度噪声如何修复众数权重盲视"}

<!--en:49a58abf-->
[扩散模型为何扰动数据]{.kicker}

<!--en:f3525c67-->
- **干净混合（$\sigma_{\textrm{noise}} = 0$）**：位于 $\pm 5$ 的众数相距 $10\sigma$，山谷密度 $p(0) = 1.5 \times 10^{-6}$，令 $D_{\textrm{F}}$ 对混合权重 $w$ 盲视。

<!--en:18bb4b1b-->
- **加噪混合（$\sigma_{\textrm{noise}} = 2$）**：与 $\mathcal{N}(0, 2^2)$ 卷积将方差扩至 $\sigma_{\textrm{tot}}^2 = 5$（间距 $4.47\sigma$），将山谷密度放大 $10{,}000\times$ 至 $1.5 \times 10^{-2}$。

<!--en:13b3a340-->
- **多尺度扩散配方（Song & Ermon, 2019）**：大噪声架桥填谷以学全局众数权重；小噪声刻画局部形状。

<!--en:d6c0ce53-->
::: {.slide title="展开 Fisher 散度：未知的数据分数"}

<!--en:0e0821cd-->
[样本估计障碍]{.kicker}

<!--en:1a5cf760-->
即便在单个连通众数上，当我们仅将 $P$ 观测为有限样本 $\{x_i\}_{i=1}^N$、没有数据分数 $s_P(x)$ 的公式时，如何最小化 $D_{\textrm{F}}(P \| Q)$？

<!--en:82924265-->
- **一维下展开平方分数差**：
  $$D_{\textrm{F}}(P \| Q) = \underbrace{\frac{1}{2}\mathbb{E}_{x \sim P}\big[s_P(x)^2\big]}_{\text{constant independent of } Q} - \underbrace{\mathbb{E}_{x \sim P}\big[s_P(x)\,s_Q(x)\big]}_{\text{cross term containing unknown } s_P} + \underbrace{\frac{1}{2}\mathbb{E}_{x \sim P}\big[s_Q(x)^2\big]}_{\text{direct data average of model score}}$$

<!--en:5ee889cd-->
- **定位障碍**：只有中间交叉项 $-\mathbb{E}_P[s_P(x)s_Q(x)]$ 同时涉及未知数据斜率 $s_P(x) = p'(x)/p(x)$ 与模型 $Q$。

<!--en:551a115c-->
- **核心洞察**：因为 $p(x) s_P(x) = p'(x)$，交叉项就是积分 $-\int p'(x) s_Q(x)\,dx$，自然引出分部积分。

<!--en:f9825b70-->
::: {.slide title="Stein 恒等式：密度上的分部积分"}

<!--en:2219e63c-->
[消去未知导数]{.kicker}

<!--en:07b9091b-->
对任意光滑密度 $p(x) > 0$ 与在 $\pm\infty$ 处满足 $g(x)p(x) \to 0$ 的检验函数 $g(x)$：

<!--en:7d133490-->
- **一行分部积分证明**：因 $p'(x) = p(x)s_p(x)$，有 $\int g'(x)p(x)\,dx = [gp]_{-\infty}^\infty - \int g(x)p'(x)\,dx = -\mathbb{E}_p[g(x)s_p(x)]$。

<!--en:394d3a32-->
- **高斯 Stein 引理（$s_p(x) = -x$）**：对 $X \sim \mathcal{N}(0, 1)$ 有 $\mathbb{E}[g'(X)] = \mathbb{E}[Xg(X)]$。

<!--en:61707000-->
::: {.slide title="借助 Stein 恒等式的 Hyvärinen 分数匹配"}

<!--en:1e1a7ef0-->
[训练未归一化模型]{.kicker}

<!--en:eb6f7edd-->
在 Stein 恒等式中取 $g(x) = s_Q(x)$，将未知交叉项 $-\mathbb{E}_P[s_P s_Q]$ 替换为 $+\mathbb{E}_P[s_Q'(x)]$：

<!--en:c559df1f-->
- **既无需 $Z$ 也无需 $s_P$**：最小化 $J(Q) = D_{\textrm{F}}(P \| Q) - \tfrac12\mathbb{E}_P\|s_P\|^2$ 可直接在数据样本上训练未归一化模型。

<!--en:e80e6cab-->
- **两项几何含义**：$\tfrac12\|s_Q\|^2$ 在数据点处将斜率拉向 $\mathbf{0}$，而 $\textrm{tr}(\nabla s_Q) < 0$ 将对数密度向下弯折成峰。

<!--en:9b5709f3-->
::: {.slide title="算例：拟合未归一化四次密度"}

<!--en:95382f59-->
[闭式分数匹配]{.kicker}

<!--en:c8c3ab2e-->
考虑将未归一化四次密度 $\tilde{q}_\theta(x) = e^{-\theta x^4/4}$（$\theta > 0$）拟合到数据 $x_1, \ldots, x_N$，全程无需计算 $Z(\theta) = \int_{-\infty}^\infty e^{-\theta x^4/4}\,dx$：

<!--en:5e4bb706-->
- **步骤 1（计算模型分数及其导数）**：
  $$s_Q(x) = \frac{d}{dx}\!\left(-\frac{\theta x^4}{4}\right) = -\theta x^3, \qquad s_Q'(x) = -3\theta x^2$$

<!--en:3e5a4f59-->
- **步骤 2（构造经验分数匹配目标）**：记 $\overline{f(x)} = \frac{1}{N}\sum_{i=1}^N f(x_i)$：
  $$\hat{J}(\theta) = \overline{\frac{1}{2}s_Q(x)^2 + s_Q'(x)} = \frac{1}{2}\theta^2\,\overline{x^6} - 3\theta\,\overline{x^2}$$

<!--en:abdc70bd-->
- **步骤 3（求解关于 $\theta$ 的二次函数）**：令 $\hat{J}'(\theta) = \theta\,\overline{x^6} - 3\overline{x^2} = 0$，仅凭两个经验矩即得闭式估计量 $\hat{\theta}_{\textrm{SM}} = \frac{3\overline{x^2}}{\overline{x^6}}$。
  *（注：在 $\mathbb{R}^n$ 中计算 $\textrm{tr}(\nabla_{\mathbf{x}} s_Q(\mathbf{x})) = \sum_{i=1}^n \partial_{x_i} s_{Q,i}(\mathbf{x})$ 需要 $n$ 次反向传播，这催生了第 §{num:chap_diffusion} 章与 §{sec_mdl-score-matching-diffusion-flow} 中的切片与去噪分数匹配。）*

<!--en:9ff97ebe-->
::: {.slide title="作为拟合优度诊断的 Stein 算子"}

<!--en:8c16c026-->
[用分数检验样本]{.kicker}

<!--en:5aa9da10-->
如果反过来将 Stein 恒等式用于*模型* $Q$ 而非数据 $P$ 会怎样？定义模型 $Q$ 的线性 **Stein 算子** $\mathcal{A}_Q$：

<!--en:a7e7c2ac-->
- **无需 $Z$ 与模型采样的拟合优度检验**：给定数据样本 $x_1, \ldots, x_N \sim P$，若经验平均 $\frac{1}{N}\sum_{i=1}^N (\mathcal{A}_Q g)(x_i)$ 显著偏离 $0$，仅凭 $s_Q(x_i)$ 即可拒绝 $P = Q$。

<!--en:88cc5aac-->
- **$\mathbb{E}_P[\mathcal{A}_Q g]$ 实际度量什么**：因为 $P$ 满足自身的 Stein 恒等式 $\mathbb{E}_P[g'(x)] = -\mathbb{E}_P[s_P(x)g(x)]$，代入 $\mathbb{E}_P[g' + s_Q g]$ 得：
  $$\mathbb{E}_{x \sim P}\big[(\mathcal{A}_Q g)(x)\big] = \mathbb{E}_{x \sim P}\Big[\big(s_Q(x) - s_P(x)\big)\,g(x)\Big]$$
  每个检验函数 $g(x)$ 都在探测分数差 $s_Q - s_P$ 在 $g$ 上的投影。

<!--en:19ba9dc6-->
::: {.slide title="在代码中探测平移与加宽样本"}

<!--en:8f8ff0e8-->
[单一检验函数存在盲区]{.kicker}

<!--en:7cfa90f2-->
在来自 $\mathcal{N}(0, 1)$、$\mathcal{N}(0.5, 1)$ 与 $\mathcal{N}(0, 4)$ 的 $200{,}000$ 个样本上检验 $Q = \mathcal{N}(0, 1)$（$s_Q(x) = -x$，因此 $(\mathcal{A}_Q g)(x) = g'(x) - x g(x)$），说明为何没有任何单个检验函数 $g$ 足够：

<!--en:e13f39a5-->
- 因为 $P = \mathcal{N}(0, 4)$ 的分数差 $s_Q(x) - s_P(x) = -x - (-x/4) = -\tfrac34 x$ 是奇函数，偶函数 $g(x) = 1$ 积分为 $0$，彻底漏掉 $4\times$ 的方差错误。

<!--en:ecb8b7ed-->
::: {.slide title="核 Stein 差异（KSD）与 Stein 核"}

<!--en:31727af7-->
[RKHS 单位球上的上确界]{.kicker}

<!--en:a525b465-->
在 RKHS 单位球 $\|\mathbf{w}\|_2 \le 1$ 上最大化 $\mathbb{E}_P[(\mathcal{A}_Q g)(x)]$ 即得**核化 Stein 差异**：

<!--en:33c1e85d-->
- **Stein 核 $k_Q(x, x')$**：仅使用模型分数 $s_Q(x)$ 与 $k(x, x')$ 的导数——无需 $Z$ 或从 $Q$ 采样，仅凭数据样本即可检验拟合优度。

<!--en:db4ef684-->
::: {.slide title="在代码中计算无偏 KSD U-统计量"}

<!--en:b8a28eb3-->
[无需从 Q 采样的拟合优度检验]{.kicker}

<!--en:445d24dd-->
利用来自 $P = \mathcal{N}(0, 1)$ 的单组 $N = 2{,}000$ 个数据点，非对角 U-统计量 $\widehat{\mathrm{KSD}}^2 = \frac{1}{N(N-1)}\sum_{i \neq j} k_Q(x_i, x_j)$ 仅凭分数 $s_Q$ 就能清晰区分真实模型与平移模型及四次模型：

<!--en:ecd99da2-->
::: {.slide title="分布比较家族的分类体系"}

<!--en:76d0f4d3-->
[密度比、检验函数、传输与分数]{.kicker}

<!--en:600f94af-->
跨越 §§{sec_mdl-divergences-distances}–§{num:sec_mdl-scores}，我们构建了分布比较的四大家族：

<!--en:d02e6750-->
- **$f$-散度（$\mathbb{E}_Q[f(p/q)]$）**：KL、反向 KL、$\chi^2$、Hellinger、JS、TV。尺度不变，但在不相交支撑上僵死。

<!--en:d78fcfd3-->
- **积分概率度量（$\sup_{g \in \mathcal{G}}(\mathbb{E}_P g - \mathbb{E}_Q g)$）**：TV（$|g| \le 1/2$）、MMD（RKHS 球）、$W_1$（$\textrm{Lip}_1$）。可直接从样本估计。

<!--en:fa74d0b8-->
- **最优传输（$\inf_\gamma \mathbb{E}_\gamma[c(x, y)]$）**：$W_1$、$W_2$（FID）、Sinkhorn。在所有距离上均感知几何。

<!--en:d214fa49-->
- **基于分数（$D_{\textrm{F}}, \mathrm{KSD}$）**：无需归一化常数 $Z$ 即可比较 $\nabla_{\mathbf{x}} \log q$，但对遥远众数权重盲视。

<!--en:6b738290-->
::: {.slide title="总决策指南：选择训练损失"}

<!--en:6300d94a-->
[按模型能力匹配目标]{.kicker}

<!--en:458d902f-->
- **显式归一化密度 $q_{\boldsymbol{\theta}} > 0$**：最大似然最小化**前向 KL**（覆盖众数）。

<!--en:059e8369-->
- **可计算 $q_{\boldsymbol{\theta}}$ + 未归一化目标 $\tilde{p}$**：变分推断（ELBO）最小化**反向 KL**（搜寻众数）。

<!--en:2c1f2751-->
- **隐式样本生成器或能量模型**：选用 **MMD**（闭式双样本检验）、**WGAN / Sinkhorn $W_1$**（尾部梯度不消失），或**分数匹配 / KSD**（无需归一化常数 $Z$）。

<!--en:01cfc43f-->
::: {.slide title="概念检验：Fisher 缩放、KSD 与归一化常数"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:02ff1e8c-->
检验你对基于分数比较的理解：

<!--en:5ce00f2a-->
1. **坐标缩放（$D_{\textrm{F}}$ 对 $D_{\textrm{KL}}$）**：分别在 $P = \mathcal{N}(0, 1)$ 对 $Q = \mathcal{N}(1, 1)$，以及坐标翻倍后的 $P = \mathcal{N}(0, 4)$ 对 $Q = \mathcal{N}(2, 4)$ 上计算 $D_{\textrm{F}}(P \| Q) = \frac{\Delta^2}{2\sigma^4}$ 与 $D_{\textrm{KL}}(P \| Q) = \frac{\Delta^2}{2\sigma^2}$。为什么一个改变而另一个不变？

<!--en:b2084bd1-->
2. **闭式 KSD 预测**：利用 $\mathrm{KSD}^2(P, Q) = \mathbb{E}_{x, x' \sim P}[(s_Q - s_P)(x)k(x, x')(s_Q - s_P)(x')]$，计算在 RBF 核 $k(x, x') = e^{-(x-x')^2/2}$（$\ell = 1$）下数据 $P = \mathcal{N}(0, 1)$ 与平移模型 $Q = \mathcal{N}(1, 1)$ 之间的精确总体 $\mathrm{KSD}^2$。

<!--en:3cf6ba6f-->
3. **能量模型审计**：给定一个归一化常数 $Z$ 难以计算且无 MCMC 采样器的能量模型 $\tilde{q}(\mathbf{x}) = e^{-E(\mathbf{x})}$，以及数据集 $\{\mathbf{x}_i\}_{i=1}^N \sim P$，在 $D_{\textrm{KL}}(P \| Q)$、$\textrm{JS}$、$\textrm{MMD}$、$W_1$、$D_{\textrm{F}}$ 与 $\mathrm{KSD}$ 中，你可以计算或优化哪几个？

<!--en:d36b3183-->
::: {.slide title="概念检验：Fisher 缩放、KSD 与归一化常数（续）"}

<!--en:929b7671-2-->
[检验理解]{.kicker}

<!--en:557b98b6-->
**解答**：

<!--en:b44fc459-->
1. **缩放**：在 $\mathcal{N}(0,1)\|\mathcal{N}(1,1)$（$\Delta=1, \sigma^2=1$）上两者均等于 $1/2$。在 $\mathcal{N}(0,4)\|\mathcal{N}(2,4)$（$\Delta=2, \sigma^2=4$）上，$D_{\textrm{KL}} = \frac{4}{2(4)} = 1/2$ 保持不变，而 $D_{\textrm{F}} = \frac{4}{2(16)} = 1/8$ 按 $4\times$ 的因子缩小，因为分数带有 $1/x$ 的量纲。

<!--en:260a7b6c-->
2. **平移 KSD**：因 $s_P(x) = -x$ 且 $s_Q(x) = -(x-1)$，分数差处处为 $s_Q(x) - s_P(x) = 1$。因此 $\mathrm{KSD}^2 = \mathbb{E}_{X, X' \sim \mathcal{N}(0,1)}[e^{-(X-X')^2/2}] = (1 + 2/1)^{-1/2} = 1/\sqrt{3} \approx 0.577$（因为 $X - X' \sim \mathcal{N}(0, 2)$）。

<!--en:bb3065ee-->
3. **能量模型审计**：可直接计算 $\mathrm{KSD}^2(P, Q)$，并可通过 Hyvärinen 分数匹配在相差数据常数 $\tfrac12\mathbb{E}_P[s_P^2]$ 的意义下优化 $D_{\textrm{F}}(P \| Q)$。前向 KL 需要 $Z$，而 JS、MMD 与 $W_1$ 需要从 $Q$ 采样。

<!--en:00ef99f1-->
::: {.slide title="小结：基于分数的比较与训练目标"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:5ced5987-->
| 概念 / 方法 | 数学公式 | 关键性质 / 要求 | 深度学习作用与局限 |

<!--en:7e2e701f-->
| **Stein 分数** | $s_Q(\mathbf{x}) = \nabla_{\mathbf{x}} \log q(\mathbf{x}) = -\nabla_{\mathbf{x}} E(\mathbf{x})$ | 消去归一化常数 $Z = \int e^{-E(\mathbf{x})}\,d\mathbf{x}$ | 指向高密度众数的回复力向量场 |

<!--en:e7db5c7b-->
| **Fisher 散度** | $D_{\textrm{F}}(P \| Q) = \tfrac12\mathbb{E}_P[\|s_P(\mathbf{x}) - s_Q(\mathbf{x})\|_2^2]$ | 量纲 $1/x^2$；连通支撑上 $0 \iff P = Q$ | 互换权重的孤立众数上按 $\sim e^{-m^2/2}$ 衰减 |

<!--en:7962e9c8-->
| **Stein 恒等式** | $\mathbb{E}_{x \sim p}[g'(x) + g(x)s_p(x)] = 0$ | 假定 $g(x)p(x) \to 0$ 的分部积分 | 将未知密度导数转化为样本期望 |

<!--en:d836eaa3-->
| **分数匹配** | $J(Q) = \mathbb{E}_P[\tfrac12\|s_Q(\mathbf{x})\|_2^2 + \textrm{tr}(\nabla_{\mathbf{x}} s_Q(\mathbf{x}))]$ | 等于 $D_{\textrm{F}}(P \| Q) - \tfrac12\mathbb{E}_P[\|s_P\|^2]$ | 无需 $Z$ 训练能量模型与扩散模型（配合多尺度噪声） |

<!--en:37f7cd04-->
| **核化 Stein（KSD）** | $\mathrm{KSD}^2(P, Q) = \mathbb{E}_{x,x' \sim P}[k_Q(x, x')]$ | 核平滑分数差 $\mathbb{E}_P[\Delta s(x) k(x,x') \Delta s(x')]$ | 仅需 $s_Q$ 与数据样本的非参数拟合优度检验 |
