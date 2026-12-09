<!--en:124938d3-->
# 随机梯度方法

<!--en:68dc6425-->
训练神经网络几乎从不使用损失的精确梯度。与其为每一次更新扫遍整个数据集，每一步都是在几百个样本构成的随机小批量上计算梯度。此前各节均假设梯度精确：曲率决定迭代步数，凸性将任意驻点转化为全局最小值点。小批量梯度在平均意义上指向正确方向，但它带有噪声，而这种噪声将优化的核心问题从“需要多少步”转变为“能多接近最小值点”。本节追问梯度噪声的代价是什么，以及我们如何克服它。

<!--en:106f3fd0-->
即便最简单的损失也能揭示这一代价。考虑最小值点为 $0$ 的 $f(x) = \tfrac12 x^2$，假设每次计算梯度时都叠加方差为一的独立噪声，并以固定步长 $\eta = 0.1$ 更新。在精确梯度下，每一步都会把 $x$ 缩小十分之一，让迭代点无限逼近 $0$；而在含噪梯度下，迭代点永不停歇：其均方值收敛至 $0.1/1.9 \approx 0.053$，无论走多少步，它都在距离最小值点约 $0.23$ 处徘徊。决定损失究竟能降多低的，是三个量：噪声大小、步长以及可承受的步数预算。

<!--en:aad476a7-->
我们首先量化小批量梯度的噪声；接着在二次目标上精确算出固定步长会在何处停滞、以及到达那里需要多少步；然后说明递减步长如何消除停滞，并揭示 $1/k$ 调度所需常数的门槛；随后在固定步数预算下，分别界定凸损失与非凸损失上调优常数步长所能达到的误差；最后展示如何在有限训练集上借助快照梯度抵消噪声。贯穿本节有三条核心要点值得牢记：噪声下限与步长成正比，$1/k$ 调度必须配足够大的常数才能达到其速率，而固定 $K$ 步预算要求步长与 $1/\sqrt{K}$ 成正比。关于方差缩减的最后一小节初读时可略过。

<!--en:b8c3634a-->
## 小批量梯度

<!--en:3bf0eee5-->
### 全量梯度的代价

<!--en:3712bc78-->
典型的训练目标是对 $n$ 个样本的损失求平均：

<!--en:ee182e18-->
其中 $f_i$ 是第 $i$ 个样本上的损失，$\mathbf{x} \in \mathbb{R}^d$ 存放模型参数。因为梯度 $\nabla f = \tfrac1n \sum_i \nabla f_i$ 同样是平均值，计算它必须访问全部 $n$ 个样本。当 $n = 10^9$ 时，一步梯度下降就要完整扫遍一次数据集，而梯度下降通常需要数千步。即便是本章主线示例 $\tfrac12(x_1^2 + 1000\,x_2^2)$（两方向曲率相差 $1000$ 倍），最优固定步长也需要约 $7{,}000$ 次迭代才能将误差缩至百万分之一（:numref:`sec_mdl-gradient-based-optimization`）。**随机梯度下降**（SGD）用含 $b$ 个随机索引的**小批量** $\mathcal{B}$ 上的平均取代全量平均，从而避开这一开销：

<!--en:74d18f65-->
现在每一步只需检查 $b$ 个样本而非 $n$ 个：从 $10^9$ 个样本中取 $b = 256$ 的小批量，单步开销大约只有全量遍历的四百万分之一。贯穿本节，$k$ 标记优化器步数，步长 $\eta_k$ 可随 $k$ 变化。分析中我们假定每步独立抽取新的小批量，其 $b$ 个索引在 $\{1, \ldots, n\}$ 上独立均匀分布（有放回抽样）。实际训练循环通常先打乱数据集再无放回抽样，这会把下文推导的梯度方差乘以 $(n-b)/(n-1)$——只要 $b \ll n$，该因子就非常接近一（:numref:`sec_sgd`）。

<!--en:9a7d8915-->
### 无偏性与 $1/b$ 规律

<!--en:479aa5c1-->
小批量梯度有多准确？两个量刻画其质量：均值，告诉我们它在平均意义上是否指向正确方向；以及它到真实梯度的均方距离，我们称之为*噪声功率*。噪声功率取决于各单样本梯度围绕其均值的离散程度，即其协方差矩阵。

<!--en:7cd31abb-->
**命题**（小批量梯度无偏且噪声功率为 $\operatorname{tr}\boldsymbol{\Sigma}/b$）。*固定 $\mathbf{x}$，设*

<!--en:d2f03285-->
*为单个均匀抽取样本梯度的协方差矩阵。若 $\mathcal{B}$ 的 $b$ 个索引在 $\{1, \ldots, n\}$ 上独立均匀抽取，则*

<!--en:646b3c13-->
**证明**。对单个均匀索引 $i$，有 $\mathbb{E}[\nabla f_i(\mathbf{x})] = \tfrac1n \sum_i \nabla f_i(\mathbf{x}) = \nabla f(\mathbf{x})$。因此小批量中每一项的均值都是 $\nabla f(\mathbf{x})$，它们的平均亦然。由于 $b$ 个索引相互独立且每项协方差均为 $\boldsymbol{\Sigma}$，求和后的协方差为 $b\boldsymbol{\Sigma}$，再除以 $b$ 使协方差缩放 $1/b^2$，得 $\boldsymbol{\Sigma}/b$。最后，任意零均值随机向量范数平方的期望等于其协方差矩阵的迹。$\blacksquare$

<!--en:b8659d9e-->
在优化过程中，$\mathbf{x}$ 为当前迭代点 $\mathbf{x}_k$，小批量独立于历史步骤抽取，因此两条恒等式在给定 $\mathbf{x}_k$ 的条件下均成立。注意无偏性依赖均匀抽样：如果采样器以概率 $p_i$ 抽取样本 $i$，则必须将每个梯度重新加权为 $1/(np_i)$ 才能保持估计器无偏。

<!--en:c887a8a8-->
由于噪声功率按 $1/b$ 衰减，其均方根幅值仅按 $1/\sqrt{b}$ 衰减：想把梯度噪声压到十分之一，每步样本数必须扩大一百倍。与此同时，真实梯度信号的范数平方 $\|\nabla f\|^2$ 与批量大小无关。信号与噪声功率相等处的批量大小为 $b_{\textrm{noise}} = \operatorname{tr}\boldsymbol{\Sigma}/\|\nabla f\|^2$，正文称之为*梯度噪声尺度*（:numref:`sec_batch_size`）；练习 :exref:`ex_mdl-gradient-based-optimization-use-eqref-eq-mdl` 将推导其曲率加权版本。

<!--en:2f5eeac2-->
为了在具体数据上感受噪声量级，我们构建一个小型逻辑回归问题，并在下文的步长实验中复用它：它包含 $n = 200$ 个特征服从标准正态分布的样本 $\mathbf{a}_i \in \mathbb{R}^5$，标签 $y_i \in \{-1, +1\}$ 由真实权重为 $(1, -2, 1.5, 0, 2)$ 的逻辑回归模型生成，正则化损失为

<!--en:dc84b34d-->
二次惩罚项使 $f$ 成为 $\mu \ge 0.1$ 的强凸函数。第 $i$ 个样本的梯度为 $\nabla f_i(\mathbf{x}) = -y_i s_i \mathbf{a}_i + 0.1\,\mathbf{x}$，其中 $s_i = 1/(1 + e^{y_i \mathbf{a}_i^\top \mathbf{x}})$ 是模型赋予错误标签的概率。下面的代码单元生成数据集，定义损失函数以及一个向量化辅助函数，以 $n \times d$ 矩阵的各行返回全部 $n$ 个单样本梯度。

<!--en:d50682b6-->
既然命题本身是精确的，仿真主要用来核验实现并查看该问题上 $\operatorname{tr}\boldsymbol{\Sigma}$ 的实际量级。下面我们在 $\mathbf{x} = \mathbf{0}$ 处对每种批量大小评估 $10{,}000$ 个随机小批量，将经验误差与 $\operatorname{tr}\boldsymbol{\Sigma}/b$ 对比。

<!--en:a4f13276-->
单样本噪声功率 $\operatorname{tr}\boldsymbol{\Sigma}$ 约为 $1.1$，在全部四种批量大小下，实测误差与 $\operatorname{tr}\boldsymbol{\Sigma}/b$ 的偏差都在几个百分点的抽样涨落以内。摸清单步噪声之后，现在可以追问：在整个优化过程中，这种噪声会引发什么后果？

<!--en:349f11f8-->
### 噪声下限

<!--en:f875d0eb-->
梯度噪声在多步迭代中是会互相抵消，还是不断累积？:numref:`sec_sgd` 测量了 SGD 在山谷中落定形成的点云并推导了其半径。这里我们闭式求解整条轨迹，由此同时得出到达该点云所需的步数。最简单的情形已涵盖全部机制：二次函数的单个坐标 $f(x) = \tfrac12 \lambda x^2$（曲率 $\lambda > 0$，最小值点为 $0$）。将随机梯度建模为真实梯度 $\lambda x_k$ 加上在给定 $x_k$ 下零均值、方差为 $\sigma^2$ 的随机噪声 $\xi_k$。此处 $\sigma^2$ 扮演 $\boldsymbol{\Sigma}/b$ 某个对角元素的角色，因此凡与 $\sigma^2$ 成正比的量都按 $1/b$ 缩放。一步 SGD 更新写作

<!--en:2d999506-->
每一步中，确定性部分像精确梯度下降一样以因子 $\rho$ 将迭代点拉向最小值点，而随机部分施加一次随机踢动 $-\eta\xi_k$。为追踪迭代点的尺度，考察其二阶矩 $e_k = \mathbb{E}[x_k^2]$。将更新式平方并取期望，交叉项 $-2\rho\eta\,\mathbb{E}[x_k \xi_k]$ 因 $\xi_k$ 在给定 $x_k$ 下零均值而消去，剩下

<!--en:4ee61622-->
每一步按 $\rho^2$ 收缩二阶矩，并注入新鲜噪声功率 $\eta^2\sigma^2$。本节几乎所有结论都能从这一条递推式中读出。带常驱动项的线性递推可通过寻找不动点 $V$（满足 $V = \rho^2 V + \eta^2\sigma^2$）求解。用递推式减去不动点方程可见余项 $e_k - V$ 每步按 $\rho^2$ 收缩，从而得到

<!--en:aea47cfe-->
其中的**噪声下限**为

<!--en:d78d590b-->
该下限随步长和噪声方差线性增长，随曲率反比缩小。两式都要求 $0 < \eta < 2/\lambda$，与二次函数上精确梯度下降的稳定上限完全一致；越过此界，即便没有噪声，二阶矩也会发散。

<!--en:96613c93-->
轨迹干净地分成两个阶段。瞬态项 $\rho^{2k}(e_0 - V)$ 像确定性梯度下降一样几何衰减，而下限 $V$ 纯粹是噪声的产物。远离最小值点时，瞬态项占主导，SGD 表现酷似梯度下降；靠近最小值点时，向内拉力 $\eta\lambda x$ 逐渐减弱，而随机踢动仍保持同样的方差 $\eta^2\sigma^2$，直至两者在 $e = V$ 处达成平衡。此后迭代点永不收敛，其分布落定在围绕最小值点的稳态**噪声球**内，均方根半径约为 $\sqrt{\eta\sigma^2/(2\lambda)}$，按 $\sqrt{\eta}$ 缩放。:numref:`fig_mdl-opt-sgd-noise-ball` 在二维二次碗上展示了这两个阶段。

<!--en:b7a105de-->
![$\tfrac12\|\mathbf{x}\|^2$ 上步长 $\eta=0.15$、梯度噪声标准差 $0.6$ 时的梯度下降与固定步长 SGD。全批量路径收敛到最小值点，而 SGD 先像梯度下降一样下降，随后在噪声球内涨落。虚线圆标出该步长及减半步长对应的噪声球；为包络散点，半径取逐坐标均方根距离 $\sqrt{\eta\sigma^2/(2\lambda)}$ 的三倍，两圆半径相差 $\sqrt{2}$ 倍。](../img/mdl-opt-sgd-noise-ball.svg)

<!--en:8766c256-->
实践中我们关心的是期望损失而非距离平方。由 $\mathbb{E} f(x_k) = \tfrac12 \lambda e_k$，损失下限为

<!--en:cbc1ce30-->
出人意料的是，在小步长下曲率 $\lambda$ 完全约去了：较平坦的方向允许迭代点游走得更远，而其平坦程度对损失的折扣恰好抵消了多走出的距离。

<!--en:016b8601-->
在 $d$ 维二次函数上，沿 Hessian 特征向量方向的坐标解耦为 $d$ 个独立的标量递推，各自拥有特征值 $\lambda_i$ 与噪声方差 $\sigma_i^2$。总期望损失下限因此是求和 $\sum_i \eta\sigma_i^2/(2(2 - \eta\lambda_i))$。因为 $\sigma_i^2$ 是 $\boldsymbol{\Sigma}/b$ 在特征基中的对角元素，其总和为 $\operatorname{tr}\boldsymbol{\Sigma}/b$。只要所有 $\eta\lambda_i \ll 1$，总损失下限就近似简化为 $\eta\operatorname{tr}\boldsymbol{\Sigma}/(4b)$，仅通过比值 $\eta/b$ 依赖步长与批量大小。因此，将步长减半与将批量大小翻倍会以完全相同的倍率压低噪声下限——这正是 :numref:`sec_batch_size` 中大批量学习率法则背后的耦合关系。

<!--en:86ad2857-->
一次运行多久能抵达噪声下限？像开篇示例那样取 $\lambda = \sigma = 1$，此时 $\eta = 0.1$ 给出 $V = 0.053$。将步长提高到 $\eta = 0.3$ 会把下限抬高至 $V = 0.176$（略高于三倍，对应损失下限 $0.088$）。从 $x_0 = 3$（$e_0 = 9$）出发，在 $\eta = 0.1$（$\rho^2 = 0.81$）下瞬态项 $e_k - V$ 需 $36$ 步才能跌破 $V$ 的十分之一，而在 $\eta = 0.3$（$\rho^2 = 0.49$）下只需 $9$ 步。将步长砍成三分之一，噪声下限约降为三分之一，但到达它所需步数却翻了四倍。本节余下的每一种方法，都是驾驭这种速度与精度权衡的不同策略。

<!--en:639cb270-->
现在回到主线示例 $\tfrac12(x_1^2 + 1000\,x_2^2)$，通过在每步梯度 $(x_1, 1000\,x_2)$ 的每个坐标上叠加独立的零均值、方差 $\sigma^2 = 1$ 噪声来直接建模噪声。两个坐标分别服从 $\lambda_1 = 1$ 与 $\lambda_2 = 1000$ 的标量递推。取 $\eta = 1/L = 10^{-3}$，即稳定上限 $2/1000$ 的一半。陡峭坐标满足 $\rho_2 = 0$：一步就彻底抹除其瞬态，使其直接落在下限 $V_2 = 10^{-3}/1000 = 10^{-6}$ 上；平缓坐标满足 $\rho_1 = 0.999$，下限为 $V_1 = 10^{-3}/1.999 = 5.0 \times 10^{-4}$，其瞬态需 $\log 1000/(-2\log 0.999) \approx 3{,}450$ 步才能缩至千分之一。总损失下限为 $7.5 \times 10^{-4}$，其中平缓坐标贡献 $2.5 \times 10^{-4}$，陡峭坐标贡献 $5 \times 10^{-4}$。颇具讽刺意味的是：梯度下降一步就能消除的陡峭坐标反而贡献了三分之二的损失下限，因为在 $\eta\lambda_2 = 1$ 处其损失下限为 $\eta\sigma^2/2$，是小步长值 $\eta\sigma^2/4$ 的两倍。病态条件数拖慢了平缓方向，而噪声则在两个方向上都抬高了损失。

<!--en:253c1ab5-->
我们的闭式下限仅对带加性噪声的二次函数精确成立。接下来，我们在非二次的逻辑回归损失上检验“下限正比于 $\eta$”的缩放规律是否依然成立，并观察递减步长如何突破这一噪声下限。

<!--en:86123d71-->
## 步长衰减

<!--en:27d5de3d-->
### Robbins–Monro 条件

<!--en:f15c05a1-->
由于噪声下限随 $\eta$ 线性缩放，真正抵达最小值点需要将步长逐步缩向零。然而缩得太快，迭代点会在到达目标前就停住：在单位量级梯度下，总行程不可能超过 $\sum_k \eta_k$。:citet:`Robbins.Monro.1951` 的经典条件同时抓住了这两项要求：

<!--en:4e2d00f5-->
第一条条件保证迭代点能从起点走任意远，第二条条件则将噪声注入的累积方差 $\sigma^2 \sum_k \eta_k^2$ 限制在有限范围内。调度 $\eta_k = c/k$ 同时满足两条条件，而 $\eta_k = c/\sqrt{k}$ 与常数步长仅满足第一条。配以无偏且方差至多随到最小值点距离平方增长的随机梯度，这两条条件保证 SGD 收敛到任意强凸损失的最小值点 :cite:`Robbins.Monro.1951,Bottou.Curtis.Nocedal.2018`。

<!--en:204d3a0c-->
在标量二次函数上，均方收敛其实要求更低。展开递推可知，只要 $\eta_k \to 0$ 且 $\sum_k \eta_k = \infty$（并满足 $\eta_k < 2/\lambda$）就有 $e_k \to 0$；特别地，$\eta_k = c/\sqrt{k}$ 给出 $e_k \approx c\sigma^2/(2\lambda\sqrt{k})$，恰好紧贴当前步长对应的瞬时下限。更强的平方可和条件是一般定理为保证几乎每条样本路径收敛所必需的。

<!--en:6d72e248-->
对非二次目标还剩下两个问题：噪声下限是否依然随 $\eta$ 线性缩放？递减调度能否突破该下限？为了在逻辑回归问题上检验，我们先用 $4{,}000$ 步全量梯度下降算出参考最优值 $f^\star$，再定义一个每步记录次优差距 $f(\mathbf{x}_k) - f^\star$ 的小批量 SGD 循环。

<!--en:4bd8e5d1-->
如果二次模型足够可靠，将固定步长减半应使 SGD 停滞的差距也减半。我们在 $b = 8$ 下运行 $4{,}000$ 步，对比固定步长 $\eta = 0.8$、$\eta = 0.4$ 以及同样从 $0.8$ 起步的递减调度 $\eta_k = 80/(k + 100) = 0.8/(1 + k/100)$。代码单元打印每次运行最后 $1{,}000$ 步的平均差距及其比值，并在对数–对数坐标上绘出 $100$ 步滑动平均曲线。

<!--en:b78def87-->
两次固定步长运行均陷入停滞。在 $\eta = 0.8$ 下，最后 $1{,}000$ 步的平均差距落在 $1$ 到 $2 \times 10^{-2}$ 之间，而将步长减半大约使其减半：在重复运行中，该比值在约 $1.7$ 与 $2.8$ 之间波动，中心正落在二次模型预测的 $2$ 倍附近，即便逻辑回归损失并非二次函数。与此同时，递减调度最终落至 $\eta = 0.8$ 噪声下限的 $20$ 到 $90$ 分之一，而且尽管有小批量抖动，其对数–对数曲线仍在持续向下延伸：前期大步长快速跨越到最小值点的距离，后期小步长不断压缩噪声球。

<!--en:ae41e77f-->
### $1/k$ 调度中的常数

<!--en:2063355a-->
对任意 $c > 0$，调度 $\eta_k = c/(k + k_0)$ 都满足两条 Robbins–Monro 条件，平移量 $k_0$ 用于保证初始步长安全低于稳定上限。是否每个 $c$ 都能实现 $O(1/k)$ 速率？曲率为 $\lambda = \mu$ 的标量二次函数给出了精确答案。记 $t = k + k_0$，二阶矩递推化为

<!--en:13054f88-->
此处收缩力度按 $1/t$ 减弱，而注入噪声功率按 $1/t^2$ 下降。究竟哪一方占主导高度取决于 $c$：若 $c$ 过小，步长缩得比迭代点向最小值点收缩还快，调度本身而非噪声就会成为瓶颈。

<!--en:3f79e238-->
**命题**（$1/k$ 调度的常数）。*在曲率为 $\mu$、步长为 $\eta_k = c/(k + k_0)$ 的标量模型上，若 $2c\mu > 1$，则 $k\, e_k \to A$，其中*

<!--en:657a49ca-->
*若 $2c\mu < 1$，则 $e_k$ 按 $k^{-2c\mu}$ 衰减，严格慢于 $1/k$；在临界点 $2c\mu = 1$ 处按 $\log k / k$ 衰减。对所有 $c > 0$，均有 $e_k \to 0$。*

<!--en:3bf90d9d-->
此处略去完整证明，仅通过匹配主项导出常数 $A$，并直观勾勒另外两种情形；练习 :exref:`ex_mdl-gradient-based-optimization-one-over-k-constant` 给出了阈值以上用归纳法、阈值以下通过展开递推的完整证明。

<!--en:9ad4b89a-->
**常数推导**。试探渐近形式 $e_k \approx A/t$。递推式左端为 $A/(t+1) \approx A/t - A/t^2$；右端展开 $(1 - c\mu/t)^2 \approx 1 - 2c\mu/t$，在忽略 $t^{-3}$ 高阶项下得到 $A/t - 2c\mu A/t^2 + c^2\sigma^2/t^2$。$1/t$ 项自动抵消，比较 $1/t^2$ 系数得 $-A = -2c\mu A + c^2\sigma^2$，即 $A(2c\mu - 1) = c^2\sigma^2$。留意左端那个微妙的项：从 $t$ 推进到 $t+1$ 贡献了 $-A/t^2$，与收缩项同阶，正是它催生了门槛 $2c\mu > 1$。忽略这一平移会错误地预测对任意 $c > 0$ 都有 $A = c\sigma^2/(2\mu)$。

<!--en:b3e3f3b7-->
**阈值以下**（直观说明）。当 $2c\mu < 1$ 时，累积收缩同时决定了初始误差与早期噪声的衰减率。由 $\log(1 - u) \approx -u$ 与 $\sum_{j \le t} 1/j \approx \log t$，收缩因子的连乘表现如 $\prod_{j}(1 - c\mu/(j + k_0))^2 \approx (k_0/t)^{2c\mu}$，慢于 $1/t$。在临界点 $2c\mu = 1$ 处，第 $j$ 步注入的噪声存留到第 $t$ 步时权重约为 $c^2\sigma^2/(jt)$，对 $j$ 求和即带出额外的 $\log k$ 因子。

<!--en:945084b5-->
用数字感受其敏感度：取 $\mu = \sigma = 1$。令 $c = 1$ 得 $A = 1$，从 $e_0 = 1$、$k_0 = 10$ 迭代递推至 $k = 10^6$ 时 $k\, e_k = 1.0001$。将常数翻倍至 $c = 2$ 仅温和地把常数抬高到 $A = 4/3$；但跌破阈值则破坏惨重：$c = 0.25$ 在 $k = 10^5$ 至 $10^6$ 间的对数–对数斜率仅为 $-0.50$，$c = 0.1$ 更是只有 $-0.20$。对 $c$ 最小化 $A$ 给出最优常数 $c = 1/\mu$，此时 $A = \sigma^2/\mu^2$ 且 $e_k \approx \sigma^2/(\mu^2 k)$。奇妙的是，对固定步长运行的迭代点求平均，无需衰减步长就能达到完全相同的最优常数（练习 :exref:`ex_mdl-stochastic-gradient-methods-iterate-averaging`）。$c = 1/(2\mu)$ 处的陡峭门槛令 $1/k$ 调度在实践中极为脆弱：最小曲率 $\mu$ 很少已知，一旦低估 $c$ 就会直接牺牲收敛速率本身。这种脆弱性正是实用学习率调度衰减得比 $1/k$ 更慢的主要原因之一。

<!--en:8887ac2d-->
在主线示例 $\tfrac12(x_1^2 + 1000\,x_2^2)$ 上，平移量 $k_0$ 带来第二重麻烦。第一步的稳定性要求 $c/k_0 < 2/L$，即 $k_0 > cL/2$。若为平缓坐标选最优常数 $c = 1/\mu = 1$，就不得不令 $k_0 > 500$。取 $k_0 = 1000$、$\mathbf{x}_0 = (1, 1)$，经过 $k = 10^4$ 步后，平缓坐标的瞬态仍残留初始误差的 $(k_0/(k + k_0))^2 \approx 0.008$，使期望损失高达 $4.2 \times 10^{-3}$——比固定步长的噪声下限 $7.5 \times 10^{-4}$ 还要差五倍多。陡峭坐标强加的过小初始步长饿死了平缓坐标，条件数借着 $k_0$ 卷土重来。

<!--en:e50c62a9-->
### 精确递推下的调度形状

<!--en:03db2ab2-->
现代训练很少使用 $1/k$ 衰减，实践者更青睐余弦衰减与预热–平稳–衰减，:numref:`sec_scheduler` 在神经网络上对它们做过对比。尽管深度网络上没有通用定理能给这些调度排序，但我们的二次模型无需抽样、毫无随机噪声就能精确算出*任意*调度的期望损失。因为前面推导的二阶矩递推在 $\eta_k$ 随步变化时同样逐步行之有效，只需计算

<!--en:83ba5d3f-->
迭代这条更新仅需 $K$ 次乘法，就能算出预算 $K$ 步内的精确期望损失曲线。我们在相同预算 $K$ 下比较四种调度形状（见 :numref:`fig_mdl-opt-schedule-zoo`）：固定步长 $\eta_0$；取 $c = \eta_0 k_0$（从而同样从 $\eta_0$ 起步）的 $1/k$ 调度 $c/(k + k_0)$；**余弦衰减** :cite:`Loshchilov.Hutter.2016`；以及前 $80\%$ 预算保持常数 $\eta_0$、最后线性衰减至零的**预热–平稳–衰减**（WSD）:cite:`Hu.Tu.Han.ea.2024`：

<!--en:f4b96de3-->
余弦与 WSD 均从 $\eta_0$ 起步并在终点归零，但余弦全程持续衰减，而 WSD 将全部衰减推迟到最后五分之一。我们省去短暂的初始预热爬坡（详见 :numref:`subsec_mdl-schedules-warmup`），因为二次模型从第零步起在 $\eta_0$ 处就已稳定。WSD 在大规模预训练中备受欢迎是出于工程考量：平稳平台期的任意检查点都可以随时分支衰减到任意目标步数，无需提前锁定总预算。我们的二次模型评估的是最终期望损失，而非这种灵活性。

<!--en:f6b32a42-->
![同一预算 $K$ 下的调度形状：固定步长、$1/k$ 衰减（标注为 $c/k$）、余弦衰减以及预热–平稳–衰减（WSD），各自前接一段下文计算中略去的短暂线性预热。图中绘出的是步长序列；各调度在二次模型上产生的期望损失在下文计算。](../img/mdl-opt-schedule-zoo.svg)

<!--en:0f81b771-->
这四种调度中哪一种达到最低的最终损失？不妨在跑出数字前先猜一猜。下面的代码单元在 $\lambda = \sigma = 1$、$K = 2000$、$\eta_0 = 0.3$、$x_0 = 3$ 以及 $1/k$ 调度取 $k_0 = 50$ 的设定下迭代精确递推，打印预算 $80\%$ 处与终点的期望损失，并绘出 $\mathbb{E} f(x_k)$。

<!--en:bdf5ba8a-->
由于递推是确定性的，每次运行的数字完全一致。固定步长在第 $9$ 步就已落入其损失下限 $0.0882$ 的十分之一以内，此后原地踏步。WSD 在衰减阶段开始前与固定步长*完全相同*，因此在 $80\%$ 预算处停在同一平台上；最后 $400$ 步按因子 $14.4$ 压低损失至 $6.1 \times 10^{-3}$，贡献了全部收益。余弦衰减与 $1/k$ 衰减几乎并肩撞线，分别达到 $1.7 \times 10^{-3}$ 与 $1.9 \times 10^{-3}$，约为 WSD 的三分之一到四分之一。

<!--en:774ed9a5-->
$1/k$ 调度的终点与前文命题紧密吻合：此处 $c = 0.3 \cdot 50 = 15$，得 $A = 225/29 \approx 7.8$，$\mathbb{E} f(x_K) \approx \tfrac12 A/(K + k_0) = 1.9 \times 10^{-3}$。需要注意，这一排名仅对这组二次参数精确成立，未必直接照搬到神经网络。就二次函数本身而言，维持恒定平台并不能降低最终损失：拉长 WSD 的衰减期会单调降低最终损失，全程线性衰减时可达 $2.7 \times 10^{-3}$。

<!--en:70947fb4-->
## 固定预算下的收敛速率

<!--en:0b9296e6-->
递减调度面向的是无限期运行。然而在实践中，我们往往提前知道算力预算 $K$，这就改写了问题：面对 $K$ 步预算，该选多大的固定步长？它又能保证什么精度？没有强凸性时，既无几何收缩因子也无精确噪声下限，因此我们证明的是上界而非精确轨迹。下面两条上界共享相同的两项结构：一项随 $1/(\eta K)$ 下降的瞬态项，加上一项随 $\eta$ 增长的噪声项。平衡两者便选出 $\eta \propto 1/\sqrt{K}$，如 :numref:`fig_mdl-opt-budget-tradeoff` 所示。

<!--en:c3535668-->
![:eqref:`eq_mdl-opt-convex-averaged` 中的两项上界 $D^2/(2\eta K)+\eta G^2/2$ 在 $D=G=1$ 与两种预算下随步长的变化。瞬态项随 $\eta$ 下降而噪声下限随 $\eta$ 上升；两者之和在 $\eta^\star=D/(G\sqrt{K})$ 处取得最小值 $DG/\sqrt{K}$，因此预算扩大 $100\times$ 会使最优步长与上界同时缩小 $10\times$。](../img/mdl-opt-budget-tradeoff.svg)

<!--en:fb89b6ef-->
### 凸损失上的平均迭代点

<!--en:2242c28f-->
第一条上界只需用到凸性，通过 :numref:`sec_mdl-convexity` 中的次梯度不等式即可建立：对所有 $\mathbf{y}$ 与任意次梯度 $\mathbf{s} \in \partial f(\mathbf{x})$（在 $f$ 可微处退化为 $\nabla f(\mathbf{x})$），有 $f(\mathbf{y}) \ge f(\mathbf{x}) + \mathbf{s}^\top(\mathbf{y} - \mathbf{x})$。

<!--en:f2105440-->
**命题**（凸损失上的 SGD，平均迭代点）。*设 $f$ 为凸函数，具有最小值点 $\mathbf{x}^\star$ 与最优值 $f^\star = f(\mathbf{x}^\star)$。从满足 $\|\mathbf{x}_0 - \mathbf{x}^\star\| \le D$ 的初值出发运行 $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \mathbf{g}_k$，其中每个随机梯度满足 $\mathbb{E}[\mathbf{g}_k \mid \mathbf{x}_k] \in \partial f(\mathbf{x}_k)$ 且 $\mathbb{E}[\|\mathbf{g}_k\|^2 \mid \mathbf{x}_k] \le G^2$。则平均迭代点 $\bar{\mathbf{x}}_K = \frac1K \sum_{k=0}^{K-1} \mathbf{x}_k$ 满足*

<!--en:eb25d4cd-->
*取 $\eta = D/(G\sqrt{K})$ 给出 $\mathbb{E}[f(\bar{\mathbf{x}}_K)] - f^\star \le DG/\sqrt{K}$。*

<!--en:d5458c98-->
**证明**。追踪迭代点到最小值点的距离平方。展开单步更新得

<!--en:9145b8b2-->
对给定 $\mathbf{x}_k$ 取条件期望。记 $\mathbf{s}_k = \mathbb{E}[\mathbf{g}_k \mid \mathbf{x}_k]$，交叉项化为 $-2\eta\, \mathbf{s}_k^\top(\mathbf{x}_k - \mathbf{x}^\star)$。在 $\mathbf{y} = \mathbf{x}^\star$ 处应用次梯度不等式，得 $\mathbf{s}_k^\top(\mathbf{x}_k - \mathbf{x}^\star) \ge f(\mathbf{x}_k) - f^\star$。整个论证的关键就在于此：只要损失差距还大，梯度就会与指向 $\mathbf{x}^\star$ 的位移对齐并将迭代点拉近。用 $\eta^2 G^2$ 界定末项，再取全期望并记 $r_k = \mathbb{E}\|\mathbf{x}_k - \mathbf{x}^\star\|^2$，得

<!--en:8ce85456-->
对 $k = 0, \ldots, K-1$ 求和使距离裂项相消；由 $r_0 - r_K \le r_0 \le D^2$，得 $2\eta \sum_{k<K} \mathbb{E}[f(\mathbf{x}_k) - f^\star] \le D^2 + K\eta^2 G^2$。两边除以 $2\eta K$ 并对凸函数 $f$ 应用 Jensen 不等式 $f(\bar{\mathbf{x}}_K) \le \frac1K \sum_{k<K} f(\mathbf{x}_k)$，即得 :eqref:`eq_mdl-opt-convex-averaged`。两项在 $\eta = D/(G\sqrt{K})$ 处相等，各等于 $DG/(2\sqrt{K})$。$\blacksquare$

<!--en:fb34963d-->
两项的含义一目了然：$D^2/(2\eta K)$ 是以步长 $\eta$ 在 $K$ 步内跨越距离 $D$ 的瞬态代价，而 $\eta G^2/2$ 是每步注入的噪声下限。值得注意的是，该证明完全不依赖光滑性，因此上界同样适用于合页损失等带尖角的非光滑损失。将预算扩大 $100$ 倍，最优步长与保证误差按因子 $10$ 同步缩减。这一 $O(1/\sqrt{K})$ 速率在最坏情况下不可改进：在命题所涵盖的问题类上，任何仅能获取满足 $\mathbb{E}\|\mathbf{g}\|^2 \le G^2$ 的无偏随机梯度的算法，在最坏情况下都无法保证优于 $DG/\sqrt{K}$ 的常数倍 :cite:`Nemirovski.Yudin.1983`。

<!--en:3cdda828-->
加入强凸性会彻底改变缩放规律。在标量二次函数上，针对预算 $K$ 调优的常数步长可达到 $e_K = \Theta(\log K / K)$，因为强凸性使瞬态按 $\rho^{2K}$ 几何衰减，而非按 $1/(\eta K)$ 代数衰减。

<!--en:77f44c7c-->
两点注意事项值得留意。第一，命题界定的是*平均*迭代点 $\bar{\mathbf{x}}_K$；末次迭代点服从较弱的上界，而对已知预算下的末次迭代点，最坏情况最优调度是线性衰减至零 :cite:`Defazio.Cutkosky.Mehta.ea.2023`。第二，假设 $\mathbb{E}\|\mathbf{g}_k\|^2 \le G^2$ 排除了全 $\mathbb{R}^d$ 上梯度无界的损失（如二次函数），但它对特征有界的 Lipschitz 损失（如无正则化逻辑回归）或迭代点留在有界集内时均成立。由于这是最坏情况上界，在良态问题上也可能偏保守：在限制于球内的逻辑回归任务上，它比真实差距高出约一个数量级。

<!--en:08ae0cc9-->
### 非凸损失上的随机迭代点

<!--en:3e6e76c0-->
神经网络同时把非凸损失*和*含噪梯度摆在我们面前，而此前结论都是逐个击破的。对梯度满足 $L$-Lipschitz 条件的 $L$-光滑函数 $f$，损失曲面处处位于曲率为 $L$ 的相切抛物面之下：

<!--en:509f5529-->
在精确梯度与 $\eta = 1/L$ 下，这一二次上界无需任何凸性假设即可给出 $\min_{k<K}\|\nabla f(\mathbf{x}_k)\|^2 \le 2L\Delta/K$，其中 $f^\star$ 为 $f$ 的下界且 $\Delta = f(\mathbf{x}_0) - f^\star$（:numref:`sec_mdl-gradient-based-optimization`）；而在二次函数上的含噪梯度下，固定步长会停滞在噪声下限处。:citet:`Ghadimi.Lan.2013` 的定理将两者融为一体。将每步 SGD 建模为 $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \mathbf{g}_k$，其中随机梯度满足

<!--en:21b82625-->
换言之，随机梯度无偏且其噪声功率一致有界于 $\sigma^2$。由 :eqref:`eq_mdl-opt-variance`，只要上确界有限，小批量梯度即以 $\sigma^2 = \sup_{\mathbf{x}} \operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x})/b$ 满足这两条假设。对下文有界的 $\tanh$ 模型，该上确界有限；但对全 $\mathbb{R}^d$ 上的最小二乘，梯度噪声随到最小值点距离增长，该上确界为无穷大。

<!--en:05131c66-->
**命题**（SGD 寻找近似驻点）。*设 $f$ 为 $L$-光滑且有下界 $f^\star$，记 $\Delta = f(\mathbf{x}_0) - f^\star$，以满足 :eqref:`eq_mdl-opt-sgd-oracle` 的随机梯度和固定步长 $\eta \le 1/L$ 运行 SGD。则*

<!--en:987691d9-->
*且取 $\eta = \min\bigl(1/L,\ \sqrt{2\Delta/(L\sigma^2 K)}\bigr)$ 可保证对独立于运行过程、从 $\{0, \ldots, K-1\}$ 均匀抽取的索引 $R$，有*

<!--en:1c68af5a-->
**证明**。对实际更新步 $\mathbf{y} - \mathbf{x} = -\eta\, \mathbf{g}_k$ 应用 $L$-光滑上界：

<!--en:1835e6e4-->
给定 $\mathbf{x}_k$ 取条件期望一举两得：无偏性将中间项化为 $-\eta\,\|\nabla f(\mathbf{x}_k)\|^2$，方差分解将二次项拆为信号加噪声 $\mathbb{E}[\|\mathbf{g}_k\|^2 \mid \mathbf{x}_k] = \|\nabla f(\mathbf{x}_k)\|^2 + \mathbb{E}[\|\mathbf{g}_k - \nabla f(\mathbf{x}_k)\|^2 \mid \mathbf{x}_k] \le \|\nabla f(\mathbf{x}_k)\|^2 + \sigma^2$。合并同类项得

<!--en:e9dbe493-->
这正是标准下降引理外加每步 $\tfrac12 L\eta^2\sigma^2$ 的方差惩罚。只要 $\eta \le 1/L$，便有 $1 - \tfrac{L\eta}{2} \ge \tfrac12$。取全期望并对 $k = 0, \ldots, K-1$ 求和，损失裂项相消得 $\mathbb{E}[f(\mathbf{x}_K)] - f(\mathbf{x}_0) \ge -\Delta$；两边除以 $\eta K/2$ 即得 :eqref:`eq_mdl-opt-ghadimi-lan`。左端恰是均匀随机索引 $R$ 对应的 $\mathbb{E}[\|\nabla f(\mathbf{x}_R)\|^2]$。最后，对平衡步长分两种情形：若 $\sqrt{2\Delta/(L\sigma^2 K)} \le 1/L$，则 :eqref:`eq_mdl-opt-ghadimi-lan` 中两项相等，各为 $\sigma\sqrt{2L\Delta/K}$；否则 $\eta = 1/L$ 且 $\sigma^2 < 2L\Delta/K$，上界为 $2L\Delta/K + \sigma^2 \le 2L\Delta/K + \sigma\sqrt{2L\Delta/K}$。两种情形均被 :eqref:`eq_mdl-opt-ghadimi-lan-balanced` 界定。$\blacksquare$

<!--en:29cba9ab-->
当 $\sigma = 0$ 时，第二项消失，恢复确定性速率 $2L\Delta/K$。当存在噪声且预算足够大（$K > 2L\Delta/\sigma^2$，从而 $\eta < 1/L$）时，噪声项占主导且仅按 $K^{-1/2}$ 衰减。例如取 $L = \Delta = \sigma = 1$、$K = 10^4$，平衡步长为 $\eta \approx 0.014$，上界为 $2 \times 10^{-4} + 0.028$——噪声项是确定性项的 $140$ 倍。另需注意，该界控制的是梯度范数的*平方*：将预算扩大 $100$ 倍仅按因子 $10$ 缩减 $\mathbb{E}\|\nabla f\|^2$，意味着要按因子 $10$ 缩减梯度范数本身，需要 $10^4$ 倍的步数。若梯度估计器有偏，证明中会残留一个额外内积，带来永不随 $K$ 消失的常数下限（练习 :exref:`ex_mdl-stochastic-gradient-methods-biased-estimators`）。

<!--en:a36a82af-->
定理为何返回*随机*迭代点 $\mathbf{x}_R$ 而非最优迭代点？在精确梯度下，我们每步都能观测 $\|\nabla f(\mathbf{x}_k)\|$，直接挑出梯度最小者即可。在随机梯度下，真实梯度范数对算法不可见；从轨迹中均匀随机抽取索引 $R$ 是一条可实现的规则，而 :eqref:`eq_mdl-opt-ghadimi-lan` 中的时间平均正是它的期望梯度范数平方。

<!--en:0bbf68e5-->
与凸情形相比，有两点变化：界定的对象从损失差距变为梯度范数平方，评估点从平均迭代点变为随机迭代点。没有凸性时，小梯度是一阶方法能给出的全部保证，因为驻点未必是全局最小值点。与凸上界一样，这一 $K^{-1/2}$ 速率对任何仅能访问满足 :eqref:`eq_mdl-opt-sgd-oracle` 的随机梯度的方法而言都是最坏情况最优的 :cite:`Arjevani.Carmon.Duchi.ea.2023`。

<!--en:54e7bbe8-->
### 单个 $\tanh$ 神经元上的速率

<!--en:26448d82-->
因为上述命题是上界，实验无法证明速率是否紧，只能检验真实运行相对于 $K^{-1/2}$ 天花板的表现。下面我们在一个小型非凸问题——在五维空间中用最小二乘拟合 $n = 64$ 个含噪样本的单个 $\tanh$ 神经元——上同时测量随机迭代点指标与最优迭代点指标：

<!--en:24085b56-->
每个分量都光滑有界，但无一是凸的，因为 $\tanh$ 在自变量较大时会饱和成平坦平台。下面的代码单元生成数据，并定义一个向量化辅助函数，为批量参数向量（`X` 的每一行）计算精确全量梯度。

<!--en:83c756c9-->
我们在预算 $K \in \{125, 500, 2000, 8000\}$ 下以定理的缩放律 $\eta = 0.5/\sqrt{K}$ 运行单样本 SGD，用 `X` 的各行并行执行 $20$ 次独立运行。对每种预算，代码单元同时记录整个运行中 $\|\nabla f(\mathbf{x}_k)\|^2$ 的平均值（随机迭代点指标）与最小值（最优迭代点），打印它们对 $K$ 的对数–对数斜率，并在参考斜率 $-1/2$ 旁绘出随机迭代点曲线。

<!--en:c2182db9-->
在预算扩大 $64$ 倍的过程中，随机迭代点指标大约下降 $12$ 倍（多次运行间通常在 $9$ 到 $16$ 倍之间），对应对数–对数斜率约 $-0.6$，如预期般略陡于定理的 $-1/2$ 上界。最优迭代点下降快得多——斜率约 $-1$ 甚至更陡——但正如前文所言，只看得到含噪梯度的算法无从识别它。

<!--en:57adbd24-->
## 方差缩减

<!--en:50a04b06-->
### 控制变量

<!--en:44a8c81e-->
衰减步长通过缩小 $\eta$ 消除了噪声下限，却把收敛拖慢到代数速率。当目标是 $n$ 个样本上的*有限*和时，存在第二条出路：直接消除梯度噪声本身。在最小值点 $\mathbf{x}^\star$ 处，全量梯度为零，但单个样本的梯度 $\nabla f_i(\mathbf{x}^\star)$ 通常不为零——正是这些非零的分量梯度在固定步长下不断注入噪声。

<!--en:4502628c-->
有一种重要情形根本无需补救。如果模型插值了训练集（以零损失拟合每一个样本），那么在最小值点处所有 $\nabla f_i(\mathbf{x}^\star)$ 均归零，强凸目标上的固定步长 SGD 会以无噪声下限的线性速率收敛（练习 :exref:`ex_mdl-stochastic-gradient-methods-interpolation`）。大型神经网络常常插值训练集，这在一定程度上解释了为何固定步长 SGD 在它们上面的表现远好于加性噪声下限的悲观预测。

<!--en:ed1bdd42-->
当分量梯度在 $\mathbf{x}^\star$ 处不归零时，必须直接抵消其方差。标准的蒙特卡罗技巧可以做到这一点：从含噪估计器 $\nabla f_i(\mathbf{x})$ 中减去一个与其相关、且精确均值已知的随机变量，再把该均值加回来。这种修正称为**控制变量**；我们将在策略梯度的基线中再次遇见它（:numref:`sec_baselines`）。在有限和上，一个自然的控制变量是同一份样本在保存的快照 $\tilde{\mathbf{x}}$ 处的梯度 $\nabla f_i(\tilde{\mathbf{x}})$，它在全体 $i$ 上的均值即全量梯度 $\nabla f(\tilde{\mathbf{x}})$，每扫遍一次数据集只需算一次。由此得到 **SVRG**（随机方差缩减梯度）估计器 :cite:`Johnson.Zhang.2013`：

<!--en:006d52a0-->
通俗地说，SVRG 从快照处的精确全量梯度出发，再按单个样本的梯度在 $\tilde{\mathbf{x}}$ 与 $\mathbf{x}$ 之间的变化量作修正。对均匀抽取的索引 $i$，该估计器保持无偏，

<!--en:f2883d79-->
同时其方差随迭代点与快照收敛而趋于零。

<!--en:5381b9e7-->
**命题**（SVRG 方差受控于到快照的距离）。*若每个分量 $f_i$ 的梯度均为 $L_i$-Lipschitz 且 $L_{\max} = \max_i L_i$，则对均匀抽取的索引 $i$，有*

<!--en:5a05afbe-->
**证明**。左端即随机向量 $\nabla f_i(\mathbf{x}) - \nabla f_i(\tilde{\mathbf{x}})$ 的方差，其均值为 $\nabla f(\mathbf{x}) - \nabla f(\tilde{\mathbf{x}})$。因为任意随机向量的方差不超过其二阶矩，第一个不等号立即成立；对二阶矩中每一项应用 $L_i$-Lipschitz 条件即得第二个不等号。$\blacksquare$

<!--en:7fa77dc6-->
由于噪声功率受控于 $\|\mathbf{x} - \tilde{\mathbf{x}}\|^2$ 的常数倍，当 $\mathbf{x}$ 与 $\tilde{\mathbf{x}}$ 共同逼近 $\mathbf{x}^\star$ 时噪声功率自动归零，即便使用固定步长也能彻底消除噪声下限。直观来看，在两个相近点上对同一样本求梯度会产生几乎相同的噪声；作差抵消了这份共享噪声，同时保留了梯度微小的真实变化。

<!--en:3214065c-->
### SVRG 与 SAGA

<!--en:3c760daa-->
要让上界 :eqref:`eq_mdl-opt-svrg-variance` 持续收缩，快照必须周期性追上迭代点；但若每步都重算全量梯度，又违背了随机优化的初衷。SVRG 以轮次（epoch）方式解决这一矛盾：每轮开始时，将当前迭代点存为快照 $\tilde{\mathbf{x}}$ 并计算全量梯度 $\nabla f(\tilde{\mathbf{x}})$；接着用新鲜随机索引执行 $m$ 步内循环更新 $\mathbf{x} \leftarrow \mathbf{x} - \eta\, \tilde{\mathbf{g}}_i(\mathbf{x})$，再将末次内循环迭代点设为下一轮快照。一轮的开销因此是 $n + 2m$ 次单样本梯度计算。:citet:`Johnson.Zhang.2013`（定理 1）证明：若每个 $f_i$ 凸且梯度 $L_{\max}$-Lipschitz，$f$ 为 $\mu$-强凸，$\eta < 1/(4L_{\max})$，且 $m$ 足够大以使单轮收缩因子小于一，则期望次优差距 $\mathbb{E}[f(\tilde{\mathbf{x}})] - f^\star$ 随轮数几何衰减。（原定理随机选取一个内循环迭代点作为下一快照；我们的实现取末次迭代点，实践中表现相近。）

<!--en:6153c599-->
我们在岭回归上测试 SVRG——这是一个强凸有限和，$f_i(\mathbf{x}) = \tfrac12(\mathbf{a}_i^\top\mathbf{x} - y_i)^2 + \tfrac{0.1}{2}\|\mathbf{x}\|^2$，含 $n = 300$ 个样本与 $d = 12$ 个参数。其精确最小值点由正规方程给出，每个分量梯度均为 $L_i$-Lipschitz，其中 $L_i = \|\mathbf{a}_i\|^2 + 0.1$。下面的代码单元生成数据，定义分量梯度与全量梯度，并打印 $L_{\max}$ 及理论步长上限 $1/(4L_{\max})$。

<!--en:99ec77a2-->
在数据的不同随机抽样下，$L_{\max}$ 通常介于 $25$ 与 $40$ 之间，使定理给出的步长上限 $1/(4L_{\max})$ 大约落在 $0.006$ 到 $0.01$ 之间。

<!--en:d800ba14-->
接着，我们在相同固定步长 $\eta = 0.02$（超过定理上界的两倍）下将 SVRG（$m = n$）与单样本 SGD 对比 $12$ 轮，每轮各消耗 $3n$ 次单样本梯度计算。同时我们在 SGD 上检验前文的二次下限公式：其稳态损失差距应等于 Hessian 各特征向量上 $\eta\sigma_i^2/(2(2 - \eta\lambda_i))$ 之和，其中 $\sigma_i^2$ 是 $\mathbf{x}^\star$ 处单样本梯度沿特征向量 $i$ 的方差。

<!--en:8c40b589-->
SGD 起初迅速下降，随后停滞在几乘 $10^{-2}$ 处，正落在我们下限公式的预测位置。在多次运行中，实测平台大致落在预测值下方 $10\%$ 到上方 $40\%$ 之间——略高于预测的情况居多，因为公式仅在 $\mathbf{x}^\star$ 处评估梯度方差，而远离最小值点时样本梯度分布略更分散。SVRG 起步落后，终点却遥遥领先：第一轮（仅以起点为锚点走了 $n$ 步内循环）后其差距仍大于 SGD，但从第 $2$ 轮起，差距每轮缩至约八分之一（多次运行间在五分之一到十三分之一之间），到第 $12$ 轮已降至 $10^{-13}$ 至 $10^{-8}$。值得注意的是，它在超过定理上限两倍的步长下仍实现线性收敛，说明理论步长条件是充分而非必要的。需要牢记这一胜利背后的三个前提：有限和、多轮遍历以及保证线性速率的强凸性。在每个样本仅见一次的流式数据上，根本没有有限和可供快照。

<!--en:25b7e2e5-->
**SAGA** :cite:`Defazio.Bach.Lacoste-Julien.2014` 用一张表 $\mathbf{t}_1, \ldots, \mathbf{t}_n$ 取代快照，存放每个样本最近一次算出的梯度，从而彻底省去周期性全量遍历。每步构造估计器 $\nabla f_i(\mathbf{x}) - \mathbf{t}_i + \tfrac1n\sum_j \mathbf{t}_j$，再用 $\nabla f_i(\mathbf{x})$ 覆写 $\mathbf{t}_i$。SAGA 每步只需新算一次单样本梯度，代价是存储 $n \times d$ 个数（对广义线性模型每个样本只需存一个标量；见练习 :exref:`ex_mdl-adaptive-stochastic-methods-svrg-inner-loop`）。

<!--en:41a6b8c6-->
遗憾的是，在深度神经网络上，SVRG 与 SAGA 均未能带来稳定收益：当损失曲面快速演变，或数据增广每轮都在扰动样本时，控制变量很快便会过时。与此同时，自病态狭谷起一直伴随我们的第二重局限仍未解决：本节所有方法都对全体坐标施加同一个全局步长，迫使主线示例中最陡峭的方向把 $\eta$ 锁死在 $2/1000$。下一节中，我们将让每个坐标根据自身观测到的梯度自适应调整步长，打破这一瓶颈。

<!--en:30ac03ff-->
## 小结

<!--en:c8f63e5d-->
大小为 $b$ 的小批量梯度是 $\nabla f$ 的无偏估计器，噪声功率为 $\operatorname{tr}\boldsymbol{\Sigma}/b$。在二次函数上，固定步长 $\eta$ 使各坐标的二阶矩按 $(1 - \eta\lambda)^2$ 几何收敛至噪声下限 $\eta\sigma^2/(\lambda(2 - \eta\lambda))$，而各坐标的损失下限 $\eta\sigma^2/(2(2 - \eta\lambda))$ 跨维度直接相加。由于下限随 $\eta$ 线性增长而瞬态在更大 $\eta$ 下收缩更快，任何固定步长都无法抵达最小值点，本节所有方法都在驾驭这一权衡。Robbins–Monro 调度消除了噪声下限，其中 $\eta_k = c/k$ 仅在 $c > 1/(2\mu)$ 时达到 $O(1/k)$。在固定 $K$ 步预算下，常数步长 $\eta \propto 1/\sqrt{K}$ 为凸损失上的平均迭代点保证 $DG/\sqrt{K}$，为光滑非凸损失上随机迭代点的期望梯度范数平方保证 $O(\sigma\sqrt{L\Delta/K})$。最后，在有限和上，SVRG 控制变量保持无偏且方差不超过 $L_{\max}^2\|\mathbf{x} - \tilde{\mathbf{x}}\|^2$，使固定步长在强凸问题上也能线性收敛。

<!--en:2294243a-->
## 练习

<!--en:00e82327-->
1. [code] **噪声尺度与临界批量大小**。● 一步小批量更新能使损失降低多少？收益又如何依赖 $b$？记 $\mathbf{g} = \nabla f(\mathbf{x})$ 与 $\mathbf{H} = \nabla^2 f(\mathbf{x})$，用 $\mathbf{x}$ 处的二阶泰勒展开近似 :eqref:`eq_mdl-opt-minibatch` 的步长 $\mathbf{x} - \eta\,\hat{\mathbf{g}}_b$ 之后的损失。本分析遵循 :citet:`McCandlish.Kaplan.Amodei.ea.2018`。
    1. 利用 :eqref:`eq_mdl-opt-variance` 证明中确立的 $\hat{\mathbf{g}}_b$ 的协方差 $\boldsymbol{\Sigma}/b$，证明更新后的期望损失在 $\eta_{\textrm{opt}}(b) = \eta_{\max} / (1 + B_{\textrm{noise}}/b)$ 处取最小值，对应期望改进为 $\Delta_{\max} / (1 + B_{\textrm{noise}}/b)$，其中

       $$
       \eta_{\max} = \frac{\|\mathbf{g}\|^2}{\mathbf{g}^\top \mathbf{H} \mathbf{g}},
       \qquad
       \Delta_{\max} = \frac{\|\mathbf{g}\|^4}{2\,\mathbf{g}^\top \mathbf{H} \mathbf{g}},
       \qquad
       B_{\textrm{noise}} = \frac{\operatorname{tr}(\mathbf{H} \boldsymbol{\Sigma})}{\mathbf{g}^\top \mathbf{H} \mathbf{g}}.
       $$

    1. :citet:`Goyal.Dollar.Girshick.ea.2017` 的线性缩放法则按与 $b$ 相同的倍率缩放 $\eta$。这一法则在哪些批量大小下可由 $\eta_{\textrm{opt}}(b)$ 导出？一旦 $b \gg B_{\textrm{noise}}$，继续增大批量每步还能带来多大收益？
    1. 当 $\mathbf{H}$ 正比于单位阵时，$B_{\textrm{noise}}$ 退化为 $B_{\textrm{simple}} = \operatorname{tr}\boldsymbol{\Sigma} / \|\mathbf{g}\|^2$，即正文中的梯度噪声尺度 $b_{\textrm{noise}}$。使用 `example_grads` 与 Hessian $\mathbf{H}(\mathbf{x}) = \frac1n \sum_i s_i(1 - s_i)\,\mathbf{a}_i \mathbf{a}_i^\top + 0.1\,\mathbf{I}$（其中 $s_i = 1/(1 + e^{y_i \mathbf{a}_i^\top \mathbf{x}})$），对本节的逻辑回归问题在 $\mathbf{x} = \mathbf{0}$ 处以及以 $\eta = 0.5$ 运行 $5$、$10$、$20$ 步全量梯度下降后分别计算 $B_{\textrm{simple}}$ 与 $B_{\textrm{noise}}$。随着迭代点接近最优解，噪声尺度如何变化？若将 $B_{\textrm{noise}}$ 视作分隔 (b) 中两种区间的临界批量大小，训练过程中批量大小应如何变化？
   :exlabel:`ex_mdl-gradient-based-optimization-use-eqref-eq-mdl`

<!--en:a4e9acd2-->
1. [code] **$1/k$ 调度中的常数**。●● 正文仅在主阶上求出了 :eqref:`eq_mdl-opt-one-over-k-constant` 中的常数 $A$。本题将其严格化并推广到主线示例。
    1. 令 $t = k + k_0$，假设对所有 $k \ge 0$ 有 $u_{k+1} \le (1 - a/t)\, u_k + q/t^2$，其中 $a > 1$、$q > 0$、$u_k \ge 0$ 且 $k_0 \ge a$。用归纳法证明 $u_k \le \nu/(k + k_0)$，其中 $\nu = \max\{q/(a - 1),\ k_0 u_0\}$。（提示：$1 - a/t \ge 0$，且 $1/t - 1/t^2 \le 1/(t + 1)$。）
    1. 将该引理应用于递推 $e_{k+1} = (1 - c\mu/t)^2 e_k + c^2\sigma^2/t^2$。证明对 $t \ge k_0$ 有 $(1 - c\mu/t)^2 \le 1 - (2c\mu - (c\mu)^2/k_0)/t$，从而只要 $2c\mu > 1$ 且 $k_0$ 足够大即有 $e_k = O(1/k)$。指出 $a$ 与 $q$，并证明当 $k_0 \to \infty$ 时 $q/(a - 1) \to A$。
    1. 对 $2c\mu < 1$，由连乘 $\prod_{j<k}(1 - c\mu/(j + k_0))^2$ 与展开后的噪声求和证明 $e_k = \Theta(k^{-2c\mu})$。
    1. 取 $\mu = \sigma = 1$、$k_0 = 10$ 与 $e_0 = 1$，对 $c \in \{0.1, 0.25, 0.5, 1, 2\}$ 将递推迭代至 $k = 10^6$。报告 $k = 10^5$ 至 $10^6$ 之间的对数–对数斜率以及 $10^6$ 处的 $k\, e_k$。常数取 $A$ 的最小值点的两倍还是取其一半代价更大？
    1. 在每坐标带单位噪声的主线示例 $\tfrac12(x_1^2 + 1000\,x_2^2)$ 上，第一步稳定性迫使 $c/k_0 < 2/1000$。取 $c = 1/\mu = 1$、$k_0 = 1000$、$\mathbf{x}_0 = (1, 1)$ 与 $K = 10^4$，用两坐标递推算出期望损失（约 $4.2 \times 10^{-3}$），并与固定步长 $\eta = 10^{-3}$（$7.5 \times 10^{-4}$）以及从同一 $\eta_0$ 出发的余弦衰减（$1.0 \times 10^{-4}$）对比。$1/k$ 衰减饿死了哪个坐标？为何条件数会在 $k_0$ 中重现？
   :exlabel:`ex_mdl-gradient-based-optimization-one-over-k-constant`

<!--en:113e341b-->
1. [code] **SVRG 内循环与 SAGA**。使用本节的岭回归数据及函数 `component_grad`、`full_grad_sum` 与 `objective`，总预算为 $36n = 10{,}800$ 次单样本梯度计算（即 SVRG 代码单元所报告 $12$ 轮背后的预算）。每轮检查一次，以将差距压到 $10^{-10}$ 以下所需的计算次数衡量每次运行。
    1. 令内循环执行 $m$ 步（每轮开销 $n + 2m$ 次计算），在 $\eta \in \{0.01, 0.02\}$ 下扫描 $m \in \{10, 30, 75, 300, 1200\}$。每个步长下哪个 $m$ 最佳？解释分摊快照梯度开销与防止控制变量过时之间的权衡，以及为何最佳 $m$ 随 $\eta$ 移动。
    1. 实现 SAGA：维护一张存储每个样本最新梯度的表，在 $\mathbf{x}_0$ 处用 $n$ 次计算填满，以 $\nabla f_i(\mathbf{x}) - \mathbf{t}_i + \tfrac1n \sum_j \mathbf{t}_j$（$\mathbf{t}_i$ 为样本 $i$ 的表项）作为估计器。在两个步长下将 SAGA 与最佳 SVRG 运行对比。本题中该表存放了多少个数？若每个样本仅存标量 $\mathbf{a}_i^\top\mathbf{x} - y_i$，需要存多少个数？
   :exlabel:`ex_mdl-adaptive-stochastic-methods-svrg-inner-loop`

<!--en:2fa32718-->
1. **有偏梯度估计器**。● 保留 :eqref:`eq_mdl-opt-sgd-oracle` 中的方差上界（现改为围绕条件均值度量），但将无偏性替换为 $\mathbb{E}[\mathbf{g}_k \mid \mathbf{x}_k] = \nabla f(\mathbf{x}_k) + \boldsymbol{\delta}_k$，其中 $\|\boldsymbol{\delta}_k\| \le \delta$。
    1. 对 $\eta \le 1/L$ 重做 :eqref:`eq_mdl-opt-ghadimi-lan` 的证明，证明

       $$\frac{1}{K} \sum_{k=0}^{K-1} \mathbb{E}\left[\|\nabla f(\mathbf{x}_k)\|^2\right] \;\le\; \frac{2\Delta}{\eta K} + L\eta\sigma^2 + \delta^2.$$

       在展开 $\tfrac{L\eta^2}{2}\|\nabla f(\mathbf{x}_k) + \boldsymbol{\delta}_k\|^2$ 之前先利用 $L\eta \le 1$。
    1. 证明 $\delta^2$ 项不可消除：给出一个一维函数 $f$ 与常偏差，使 $\sigma = 0$ 的 SGD 收敛到 $|f'|^2 = \delta^2$ 处。
    1. 无放回均匀抽取的单个小批量仍是全量梯度的无偏估计器。按此意义，下列哪些估计器是有偏的：随机重排（:numref:`sec_sgd`，每轮以新的随机顺序访问每个样本恰好一次）中某一步的样本梯度；裁剪至固定最大范数的随机梯度；异步训练中在 $\tau$ 步前迭代点处计算的梯度？
   :exlabel:`ex_mdl-stochastic-gradient-methods-biased-estimators`

<!--en:e19e5fb3-->
1. [code] **迭代平均**。● :citet:`Polyak.Juditsky.1992` 证明，对缓慢衰减或固定步长运行的迭代点求平均可以达到最优常数。考虑从稳态分布出发、取固定步长 $\eta \in (0, 2/\lambda)$ 的标量模型。
    1. 证明 $\textrm{Cov}(x_j, x_k) = V\rho^{|j - k|}$。
    1. 证明平均迭代点 $\bar{x}_K = \frac1K \sum_{k<K} x_k$ 满足 $\mathbb{E}[\bar{x}_K^2] = \frac{V}{K}\cdot\frac{1 + \rho}{1 - \rho} - O(K^{-2})$，且对任意此类 $\eta$ 都有 $V(1 + \rho)/(1 - \rho) = \sigma^2/\lambda^2$：在主阶上，平均迭代点不依赖步长。
    1. 取 $\lambda = \sigma = 1$、$K = 2000$、$4{,}000$ 次独立运行，在 $\eta = 0.3$ 与 $\eta = 0.1$ 下通过仿真检验。两种情形下均应得到 $\mathbb{E}[\bar{x}_K^2] \approx 5 \times 10^{-4}$，对比末次迭代点下限 $0.18$ 与 $0.053$。
    1. 若改从 $x_0 = 3$ 出发，平均迭代点会记住瞬态过程。证明其对 $\mathbb{E}[\bar{x}_K^2]$ 的贡献约为 $(x_0/(\eta\lambda K))^2$，并判断何时仅平均后半段更优。
    1. 与常数为 $A = \sigma^2/\mu^2$ 的最佳 $1/k$ 调度对比。通向速率 $\sigma^2/(\mu^2 K)$ 的两条路径各自需要什么前提？
   :exlabel:`ex_mdl-stochastic-gradient-methods-iterate-averaging`

<!--en:7e4cfcab-->
1. [code] **插值与线性收敛**。●● 假设每个 $f_i$ 凸且梯度 $L_i$-Lipschitz，$f$ 为 $\mu$-强凸，且所有 $f_i$ 在同一点 $\mathbf{x}^\star$ 处取最小值（如同模型精确拟合每个训练样本的情形）。本分析遵循 :citet:`Vaswani.Bach.Schmidt.2019`。
    1. 证明 $\mathbb{E}_i\|\nabla f_i(\mathbf{x})\|^2 \le 2L_{\max}(f(\mathbf{x}) - f^\star)$。（提示：在 $\mathbf{x}^\star$ 处取最小值的凸 $L$-光滑函数 $h$ 满足 $\|\nabla h(\mathbf{x})\|^2 \le 2L(h(\mathbf{x}) - h(\mathbf{x}^\star))$。）
    1. 由此推出取固定步长 $\eta \le 1/L_{\max}$ 的单样本 SGD 满足 $\mathbb{E}\|\mathbf{x}_{k+1} - \mathbf{x}^\star\|^2 \le (1 - \eta\mu)\,\mathbb{E}\|\mathbf{x}_k - \mathbf{x}^\star\|^2$：无噪声下限的线性收敛。此时 $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)$ 是多少？
    1. 在 $n = 50$ 个样本、$d = 100$ 个参数的最小二乘上取 $\eta = 1/L_{\max}$、$\mathbf{x}_0 = \mathbf{0}$ 检验之。迭代点留在 $\mathbf{A}$ 的行空间内，而 $f$ 在该子空间上强凸，因此 (b) 适用。展示无论标签一致还是叠加标准差为 $0.5$ 的噪声，差距均线性下降，并解释为何此处的噪声无关紧要。
    1. 改取 $n = 200$ 与 $d = 100$ 重复实验。此时含噪标签令噪声下限卷土重来，为什么？
   :exlabel:`ex_mdl-stochastic-gradient-methods-interpolation`

<!--en:f363d5b5-->
[讨论](https://d2l.discourse.group/t/36859)

<!--en:a462aad3-->
随机梯度方法<br>**小批量方差 · 稳态噪声下限 · Robbins–Monro 衰减 · 固定预算速率 · 方差缩减**

<!--en:d371db32-->
::: {.slide title="为何小批量噪声改写了优化问题"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:ce6c5c4d-->
在 $n = 10^9$ 个样本上训练基础模型从不计算精确梯度 $\nabla f(\mathbf{x}) = \frac{1}{n}\sum_{i=1}^n \nabla f_i(\mathbf{x})$：

<!--en:0284c14c-->
- **精确梯度的代价**：在 $\tfrac12(x_1^2 + 1000\,x_2^2)$ 上达到六位精度需 $\approx 7{,}000$ 次全批量步——耗费 $7 \times 10^{12}$ 次样本计算。

<!--en:e6d49404-->
- **小批量捷径**：对大小 $b = 256$ 的随机小批量 $\mathcal{B}$ 求平均，单步开销便宜约 $4 \times 10^6$ 倍，且平均指向正确方向。

<!--en:e5ddccb6-->
- **梯度噪声的代价**：在 $f(x) = \tfrac12 x^2$ 上加单位方差梯度噪声并取固定步长 $\eta = 0.1$，迭代点永不收敛到 $x^\star = 0$。

<!--en:2312c6a9-->
- 相反，其均方值停在 $\mathbb{E}[x_k^2] \to \frac{0.1}{1.9} \approx 0.053$，永远在距最小值 $\approx 0.23$ 处游荡。

<!--en:09729137-->
梯度噪声将核心问题从“优化器需要*多少步*”改写为“给定步长与预算，能*多接近最小值*”。

<!--en:c40a7d86-->
::: {.slide title="小批量梯度与 1/b 方差规律"}

<!--en:6c734e16-->
[小批量统计]{.kicker}

<!--en:32a924db-->
对具单样本协方差 $\boldsymbol{\Sigma}$ 的 $b$ 个独立样本梯度，小批量均值 $\hat{\mathbf{g}}_b(\mathbf{x}) = \frac{1}{b}\sum_{i \in \mathcal{B}}\nabla f_i(\mathbf{x})$ 无偏，且方差为：

<!--en:73030be0-->
- **平方根幅值律**：均方根噪声幅值按 $1/\sqrt{b}$ 下降，将噪声压低 $10\times$ 需要 $100\times$ 更大的批量。

<!--en:b8f12646-->
- **梯度噪声尺度**：信号与噪声功率在 $b_{\mathrm{noise}} = \operatorname{tr}\boldsymbol{\Sigma}/\|\nabla f(\mathbf{x})\|^2$ 处相等。

<!--en:742f5caa-->
::: {.slide title="1/b 噪声规律的实验验证"}

<!--en:6c734e16-2-->
[小批量统计]{.kicker}

<!--en:5d112051-->
在 $\ell_2$ 正则化逻辑回归（$n = 200$ 样本，$d = 5$ 特征）的 $\mathbf{x} = \mathbf{0}$ 处，单样本噪声功率 $\operatorname{tr}\boldsymbol{\Sigma} \approx 1.1$，每种批量大小各抽 $10{,}000$ 个随机小批量均与 $\operatorname{tr}\boldsymbol{\Sigma}/b$ 吻合：

<!--en:59e01eb8-->
无放回抽样（标准轮次洗牌）会将该方差乘以有限总体因子 $(n - b)/(n - 1)$，只要 $b \ll n$ 它就几乎等于 $1$。

<!--en:7c59f2d0-->
::: {.slide title="梯度噪声下的精确二阶矩递推"}

<!--en:ee17cedc-->
[噪声下限]{.kicker}

<!--en:93bb3ed2-->
在标量模态 $f(x) = \tfrac12\lambda x^2$ 上，含噪梯度为 $g_k = \lambda x_k + \xi_k$（$\mathbb{E}[\xi_k \mid x_k] = 0, \mathbb{E}[\xi_k^2 \mid x_k] = \sigma^2$），二阶矩 $e_k = \mathbb{E}[x_k^2]$ 满足（$\rho = 1 - \eta\lambda$）：

<!--en:e775cb25-->
- **正交噪声注入**：由重期望公式，交叉项 $\mathbb{E}[x_k\xi_k] = 0$ 消去。

<!--en:58698df9-->
- **物理平衡**：每步按 $\rho^2$ 收缩已有方差，同时注入新鲜噪声功率 $\eta^2\sigma^2$。

<!--en:895d9304-->
::: {.slide title="闭式轨迹与稳态噪声球"}

<!--en:ee17cedc-2-->
[噪声下限]{.kicker}

<!--en:2a555e82-->
当 $0 < \eta < 2/\lambda$（$|\rho| < 1$）时，线性递推 $e_{k+1} = \rho^2 e_k + \eta^2\sigma^2$ 存在唯一稳态不动点 $V = \rho^2 V + \eta^2\sigma^2$：

<!--en:fc29bf0b-->
- **稳态噪声下限**：
  $$V = \frac{\eta^2\sigma^2}{1 - \rho^2} = \frac{\eta\,\sigma^2}{\lambda(2 - \eta\lambda)} \approx \frac{\eta\,\sigma^2}{2\lambda}$$

<!--en:d55cb483-->
- **两阶段动力学**：确定性瞬态 $\rho^{2k}(e_0 - V)$ 几何衰减，最终落入均方根半径 $\sqrt{V} \propto \sqrt{\eta}$ 的稳态**噪声球**。

<!--en:413c96fb-->
::: {.slide title="可加损失下限与线性批量缩放"}

<!--en:ee17cedc-3-->
[噪声下限]{.kicker}

<!--en:dc11521d-->
深度学习关心的是期望次优差距 $\mathbb{E}[f(\mathbf{x}_k)] - f^\star$ 而非参数距离：

<!--en:eab309cc-->
- **损失下限中的曲率相消**：对标量模态 $f(x) = \tfrac12\lambda x^2$，将 $V$ 乘以 $\tfrac12\lambda$ 在小步长区间（$\eta\lambda \ll 1$）内彻底消去 $\lambda$：
  $$\mathbb{E}[f(x_\infty)] = \tfrac12\lambda V = \frac{\eta\,\sigma^2}{2(2 - \eta\lambda)} \approx \frac{\eta\,\sigma^2}{4}$$
  较平坦的方向让迭代点游走更远（$\propto 1/\lambda$），恰好被平坦度对损失的折扣（$\propto \lambda$）抵消。

<!--en:e409ef6b-->
- **跨 $d$ 个特征模态求和**：在带小批量协方差 $\boldsymbol{\Sigma}/b$ 的 $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 上，模态方差之和 $\sum_{i=1}^d \sigma_i^2 = \operatorname{tr}\boldsymbol{\Sigma}/b$，总期望损失下限为：
  $$\mathbb{E}[f(\mathbf{x}_\infty)] = \sum_{i=1}^d \frac{\eta\,\sigma_i^2}{2(2 - \eta\lambda_i)} \approx \frac{\eta\,\operatorname{tr}\boldsymbol{\Sigma}}{4b}$$

<!--en:8d130fd2-->
- **线性缩放法则**：因下限仅通过 $\eta/b$ 依赖 $(\eta, b)$，批量大小 $b$ 翻倍与学习率 $\eta$ 减半对压低噪声下限效果完全一致。

<!--en:e1e2f17c-->
::: {.slide title="κ = 1000 狭谷上的速度与精度"}

<!--en:44c0ed7b-->
[主线基准]{.kicker}

<!--en:e5afd9ac-->
在 $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ 上取 $\eta = 1/L = 10^{-3}$ 与单位噪声（$\sigma_1^2 = \sigma_2^2 = 1$）：

<!--en:13ffae0c-->
- **平缓模态**（$\lambda_1 = 1$）：以 $\rho_1 = 0.999$ 收缩，需 $\approx 3{,}450$ 步将瞬态衰减至下限 $\tfrac12\lambda_1 V_1 = 2.5 \times 10^{-4}$（占比 $33\%$）。

<!--en:0a75a11d-->
- **陡峭模态**（$\lambda_2 = 1000$）：$1$ 步归零（$\rho_2 = 0$），但因 $2 - \eta\lambda_2 = 1$，贡献了 $\tfrac12\lambda_2 V_2 = 5.0 \times 10^{-4}$（占总损失下限 $7.5 \times 10^{-4}$ 的 $67\%$）。

<!--en:97154522-->
::: {.slide title="突破下限：Robbins–Monro 条件"}

<!--en:b4e3c4d2-->
[步长衰减]{.kicker}

<!--en:63b1de23-->
要突破固定步长噪声下限，递减调度 $\eta_k \to 0$ 必须平衡两个级数：

<!--en:6dfdf5d9-->
- **无限行程**（$\sum \eta_k = \infty$）：保证迭代点能从 $\mathbf{x}_0$ 走任意远抵达 $\mathbf{x}^\star$。

<!--en:1fafee8b-->
- **有限累积噪声**（$\sum \eta_k^2 < \infty$）：保证注入的总方差 $\sigma^2\sum \eta_k^2$ 有限（$\eta_k = c/(k + k_0)$ 满足两者）。

<!--en:8825d460-->
::: {.slide title="逻辑回归上的固定步长与 1/k 衰减"}

<!--en:b4e3c4d2-2-->
[步长衰减]{.kicker}

<!--en:4fcddd80-->
在 $\ell_2$ 正则化逻辑回归基准（$n = 200, d = 5, b = 8$）上，对比固定步长 $\eta = 0.8$、$\eta = 0.4$ 与递减调度 $\eta_k = 0.8 / (1 + k/100)$：

<!--en:580c606e-->
- 将固定步长从 $0.8$ 减半至 $0.4$ 使渐近损失平台减半（在非二次目标上验证了 $V \propto \eta$），而 $1/k$ 调度进一步下探 $20\times$–$90\times$ 且持续下降。

<!--en:b3c76e56-->
::: {.slide title="为何 c/k 调度中的常数 c 至关重要"}

<!--en:b4e3c4d2-3-->
[步长衰减]{.kicker}

<!--en:a5256da1-->
将 $\eta_k = c/t$（$t = k + k_0$）代入二阶矩递推得：

<!--en:042f1b7d-->
- **临界阈值**（$2c\mu > 1$）：匹配 $e_k \approx A/t$ 得 $A = \frac{c^2\sigma^2}{2c\mu - 1}$，在 $c^\star = 1/\mu$ 处取最小（$e_k \approx \frac{\sigma^2}{\mu^2 k}$）。

<!--en:7270ed55-->
- **灾难性减速**（$2c\mu < 1$）：步长缩得比迭代点收缩更快，速率退化为 $\Theta(k^{-2c\mu})$。

<!--en:2f44c245-->
::: {.slide title="1/k 调度的敏感性与条件数"}

<!--en:b4e3c4d2-4-->
[步长衰减]{.kicker}

<!--en:2632880f-->
阈值 $2c\mu > 1$ 解释了为何原生 $1/k$ 衰减在深度学习中十分脆弱，以及为何现代流程偏好更缓的衰减调度或迭代平均：

<!--en:c29bfdf7-->
- **最优常数 $c^\star = 1/\mu$**：在 $c > \frac{1}{2\mu}$ 上最小化 $A(c) = \frac{c^2\sigma^2}{2c\mu - 1}$ 选出 $c^\star = \frac{1}{\mu}$，达到极小极大最优速率 $e_k \approx \frac{\sigma^2}{\mu^2 k}$。

<!--en:565d2ec2-->
- **非对称敏感性**：$c$ 偏大一倍（$c = 2/\mu$）仅使 $A$ 增加 $33\%$（$A = \frac{4}{3}\frac{\sigma^2}{\mu^2}$），而 $c$ 偏小至四分之一（$c = 1/(4\mu)$）就会把指数从 $O(k^{-1})$ 毁成 $O(k^{-1/2})$。

<!--en:bb1d19ed-->
- **病态条件数借 $k_0$ 回归**：在 $\tfrac12(x_1^2 + 1000\,x_2^2)$ 上，为平缓模态取 $c = 1/\mu = 1$ 同时为陡峭模态保证 $\eta_0 = c/k_0 < 2/L = 2/1000$，迫使 $k_0 > 500$，使平缓模态早期进展匮乏。

<!--en:1b54064e-->
::: {.slide title="现代调度形状：余弦与 WSD"}

<!--en:11d04aca-->
[实用调度]{.kicker}

<!--en:1020a938-->
在从基础学习率 $\eta_0$ 起步的固定 $K$ 步训练周期上，现代预训练偏好前期保持大步长、在 $k = K$ 处平滑归零的调度：

<!--en:126fc50f-->
- **余弦衰减**：
  $$\eta_k^{\mathrm{cos}} = \tfrac12\eta_0\left(1 + \cos\frac{\pi k}{K}\right)$$

<!--en:175ff53d-->
- **预热–平稳–衰减**（WSD）：前 $80\%$ 预算保持 $\eta_0$ 不变，最后 $20\%$ 线性衰减，允许平台期检查点随时分支至任意周期 $K$。

<!--en:2cfdde8d-->
::: {.slide title="借精确递推比较调度形状"}

<!--en:11d04aca-2-->
[实用调度]{.kicker}

<!--en:8e43cead-->
由于 $e_{k+1} = (1 - \eta_k\lambda)^2 e_k + \eta_k^2\sigma^2$ 对任意时变序列 $\eta_k$ 逐步成立，可零采样噪声地算出 $K = 2000$ 步上的精确期望损失曲线 $\mathbb{E}[f(x_k)] = \tfrac12\lambda e_k$：

<!--en:99c47225-->
- WSD 前 $1{,}600$ 步停在常数步长下限（$0.0882$），随后 $400$ 步线性冷却下降 $14.4\times$；余弦与 $c/(k+k_0)$ 全程持续衰减，降至 $\approx 1.8 \times 10^{-3}$。

<!--en:8216e6dd-->
::: {.slide title="固定算力预算：瞬态与噪声的平衡"}

<!--en:c0824b57-->
[固定预算速率]{.kicker}

<!--en:e25f4053-->
当算力预算 $K$ 预先固定且 $\mu = 0$（无强凸性）时，哪个固定学习率 $\eta$ 使最终误差最小？

<!--en:b3b02a38-->
- **通用两项上界结构**：
  $$\text{Error}(K, \eta) \le \underbrace{\frac{\text{Initial Gap}}{\eta K}}_{\text{transient progress}} + \underbrace{\eta \cdot (\text{Noise Scale})}_{\text{stationary noise floor}}$$

<!--en:f510a72e-->
- **最优预算缩放**：令两项抗衡项相等总是选出 $\eta^\star \propto 1/\sqrt{K}$，从而给出总体 $O(1/\sqrt{K})$ 的收敛速率。

<!--en:966e63b1-->
::: {.slide title="证明凸 SGD 的 O(1/√K) 速率"}

<!--en:071badcc-->
[凸预算证明]{.kicker}

<!--en:0cf0e045-->
对满足 $\|\mathbf{x}_0 - \mathbf{x}^\star\| \le D$ 与 $\mathbb{E}[\|\mathbf{g}_k\|^2 \mid \mathbf{x}_k] \le G^2$ 的凸函数 $f$，裂项累加距离展开并对平均迭代点 $\bar{\mathbf{x}}_K = \frac{1}{K}\sum_{k=0}^{K-1}\mathbf{x}_k$ 应用 Jensen 不等式得：

<!--en:57187788-->
- **极小极大预算步长**：取 $\eta^\star = \frac{D}{G\sqrt{K}}$ 平衡两项，无需光滑性即可达到 $\mathbb{E}[f(\bar{\mathbf{x}}_K)] - f^\star \le \frac{DG}{\sqrt{K}}$。

<!--en:16621c28-->
::: {.slide title="非凸 SGD：Ghadimi–Lan 驻点上界"}

<!--en:6c18aace-->
[非凸预算证明]{.kicker}

<!--en:1b191a1e-->
对非凸神经网络，假设 $f$ 为 $L$-光滑且 $\Delta = f(\mathbf{x}_0) - f^\star$，随机梯度满足 $\mathbb{E}[\mathbf{g}_k \mid \mathbf{x}_k] = \nabla f(\mathbf{x}_k)$ 与 $\mathbb{E}[\|\mathbf{g}_k - \nabla f(\mathbf{x}_k)\|^2 \mid \mathbf{x}_k] \le \sigma^2$：

<!--en:ce00f77f-->
- **步骤 1：随机下降引理**：将 $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\mathbf{g}_k$ 代入 $L$-光滑二次上界并利用 $\mathbb{E}[\|\mathbf{g}_k\|^2 \mid \mathbf{x}_k] \le \|\nabla f(\mathbf{x}_k)\|^2 + \sigma^2$：
  $$\mathbb{E}\big[f(\mathbf{x}_{k+1}) \mid \mathbf{x}_k\big] \le f(\mathbf{x}_k) - \eta\left(1 - \frac{L\eta}{2}\right)\|\nabla f(\mathbf{x}_k)\|^2 + \frac{L\eta^2\sigma^2}{2}$$

<!--en:3c3d4e79-->
- **步骤 2：在 $\eta \le 1/L$（故 $1 - L\eta/2 \ge \tfrac12$）下裂项求和**：对 $k = 0, \ldots, K-1$ 求和并除以 $\eta K / 2$，界定平均梯度范数平方：
  $$\frac{1}{K}\sum_{k=0}^{K-1}\mathbb{E}\big[\|\nabla f(\mathbf{x}_k)\|^2\big] \le \frac{2\Delta}{\eta K} + L\eta\sigma^2$$

<!--en:58446edf-->
::: {.slide title="最优非凸步长与样本复杂度"}

<!--en:6c18aace-2-->
[非凸预算证明]{.kicker}

<!--en:1a805b41-->
取 $\eta^\star = \min\!\big(\frac{1}{L}, \sqrt{\frac{2\Delta}{L\sigma^2 K}}\big)$ 并返回均匀随机抽取的迭代点 $\mathbf{x}_R$（$R \sim \mathrm{Uniform}\{0, \ldots, K-1\}$），可证：

<!--en:f8f93e0b-->
- **为何随机停止？** SGD 观测不到精确的 $\|\nabla f(\mathbf{x}_k)\|$ 来挑选最佳迭代点，抽样 $R$ 将时间平均转化为期望。

<!--en:7f8afc9f-->
- **$O(1/\epsilon^4)$ 样本复杂度**：将 $\mathbb{E}\|\nabla f\|^2$ 压缩 $100\times$（使均方根梯度降为 $10\times$）需要 $10^4\times$ 更多步数。

<!--en:fd43fb6a-->
::: {.slide title="测量 tanh 神经元上的非凸速率"}

<!--en:63718f6d-->
[实验验证]{.kicker}

<!--en:332a7917-->
在预算 $K \in \{125, 500, 2000, 8000\}$ 下以 $\eta = 0.5/\sqrt{K}$ 训练非凸单神经元回归模型 $f(\mathbf{x}) = \frac{1}{n}\sum_{i=1}^n \big(\tanh(\mathbf{a}_i^\top\mathbf{x}) - y_i\big)^2$（$n = 64, d = 5$），结果紧跟理论 $K^{-1/2}$ 规律：

<!--en:40a5f0df-->
- 随机迭代点指标 $\mathbb{E}\|\nabla f(\mathbf{x}_R)\|^2$ 的对数–对数衰减斜率 $\approx -0.60$，紧贴最坏情况 $-0.50$ 的理论保证。

<!--en:0094a7b9-->
::: {.slide title="有限和目标：插值与噪声"}

<!--en:b789c329-->
[方差缩减]{.kicker}

<!--en:4a2b9b1a-->
固定步长 SGD 为何停在噪声下限？在全局最小值点 $\mathbf{x}^\star$ 处，平均梯度归零（$\nabla f(\mathbf{x}^\star) = \frac{1}{n}\sum_{i=1}^n \nabla f_i(\mathbf{x}^\star) = \mathbf{0}$），但单个样本梯度 $\nabla f_i(\mathbf{x}^\star)$ 通常不为零：

<!--en:4fc00667-->
- **插值区间**（对所有 $i$ 有 $\nabla f_i(\mathbf{x}^\star) = \mathbf{0}$）：当过参数化网络以零损失拟合全部训练样本时，每个分量梯度在 $\mathbf{x}^\star$ 处归零。噪声方差 $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) = 0$ 在最优解处自动消失，固定步长 SGD 无需噪声下限即可线性收敛。

<!--en:5b2143c3-->
- **非插值有限和**（$\nabla f_i(\mathbf{x}^\star) \neq \mathbf{0}$）：当各样本在 $\mathbf{x}^\star$ 处意见不一时，可借助蒙特卡罗**控制变量**抵消持久方差——减去一个相关梯度，而它在 $n$ 个样本上的精确均值已知。

<!--en:5fa884bb-->
::: {.slide title="SVRG：快照控制变量压缩方差"}

<!--en:b789c329-2-->
[方差缩减]{.kicker}

<!--en:7552b150-->
**SVRG** 周期性保存带精确全量梯度 $\nabla f(\tilde{\mathbf{x}})$ 的快照 $\tilde{\mathbf{x}}$，构造无偏控制变量估计器：

<!--en:0a22239d-->
- **趋零方差**：由每个 $f_i$ 的 $L_{\max}$-光滑性，$\mathbb{E}_i\|\tilde{\mathbf{g}}_i(\mathbf{x}) - \nabla f(\mathbf{x})\|^2 \le L_{\max}^2\|\mathbf{x} - \tilde{\mathbf{x}}\|^2$。

<!--en:f30c382d-->
- **固定 $\eta$ 下线性收敛**：随着 $\mathbf{x}, \tilde{\mathbf{x}} \to \mathbf{x}^\star$，无需衰减 $\eta$，梯度噪声便自动消失。

<!--en:e0d0bbd9-->
::: {.slide title="岭回归上的 SVRG 与 SGD"}

<!--en:b789c329-3-->
[方差缩减]{.kicker}

<!--en:0de87909-->
在岭回归（$n = 300, d = 12$）上以相同固定步长 $\eta = 0.02$ 与相同每轮 $3n$ 次样本梯度预算对比单样本 SGD 与 SVRG：

<!--en:c3ea56e4-->
- **SGD** 永久停滞在精确理论噪声下限 $\sum_i \frac{\eta\sigma_i^2}{2(2-\eta\lambda_i)} \approx 2 \times 10^{-2}$，而 **SVRG** 每轮按 $\sim 8\times$ 几何收缩，直抵机器精度（$10^{-11}$）。

<!--en:3f1f0a04-->
::: {.slide title="概念自测：噪声下限、调度与预算"}

<!--en:26a317d8-->
[概念自测]{.kicker}

<!--en:68138b72-->
检验对随机梯度动力学的理解：

<!--en:9be41fd0-->
1. 在 $\lambda = \sigma = 1$ 的标量二次函数上，$\eta = 0.3$ 时的期望损失下限是多少？若同时将 $\eta$ 减半至 $0.15$ 并将批量大小 $b$ 翻倍，下限按多大因子下降？

<!--en:1235f100-->
2. 假设某强凸目标的最小曲率为 $\mu = 0.25$。调度 $\eta_k = c/(k + k_0)$ 要达到 $O(1/k)$ 速率，$c$ 必须满足什么条件？哪个 $c$ 使渐近常数最小？

<!--en:9ea21079-->
3. 对 $L = \Delta = \sigma = 1$、预算 $K = 10^6$ 的光滑非凸损失，Ghadimi–Lan 定理给出什么步长 $\eta$ 与驻点上界？

<!--en:fe1b9715-->
**答案**：**(1)** 在 $\eta = 0.3$ 处，损失下限为 $\frac{\eta\sigma^2}{2(2 - \eta\lambda)} = \frac{0.3}{3.4} \approx 0.0882$。$\eta$ 减半且 $b$ 翻倍按因子 **$4\times$** 缩减 $\eta/b$（因 $2 - \eta\lambda$ 从 $1.7$ 升至 $1.85$，下限实际缩减因子为 $\approx 4.3\times$）。**(2)** $\mu = 0.25$ 时 $2c\mu > 1$ 要求 **$c > 2$**；低于 $c = 2$ 时收敛放慢至 $O(k^{-c/2})$。最优常数为 $c^\star = 1/\mu = \mathbf{4}$。**(3)** $\eta = \sqrt{2\Delta/(L\sigma^2 K)} = \sqrt{2} \times 10^{-3} \approx \mathbf{0.00141}$，保证 $\mathbb{E}\|\nabla f(\mathbf{x}_R)\|^2 \le 2 \times 10^{-6} + 2\sqrt{2} \times 10^{-3} \approx \mathbf{0.00283}$。

<!--en:af620c2d-->
::: {.slide title="小结：随机梯度方法与速率"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:a5f23339-->
| 情形 / 算法 | 步长 / 估计器 | 收敛速率 / 噪声下限 | 核心机制与实用要点 |

<!--en:8cc0715e-->
| **固定步长 SGD** | 固定 $\eta \in (0, 2/L)$，小批量 $b$ | 瞬态 $\rho^{2k} \to$ 损失下限 $\approx \frac{\eta \operatorname{tr}\boldsymbol{\Sigma}}{4b}$ | 初期下降快，最终停在 $\propto \eta/b$ 的噪声球中 |

<!--en:41e774e8-->
| **Robbins–Monro 衰减** | $\eta_k = \frac{c}{k + k_0}$（$2c\mu > 1$） | $\mathbb{E}\|\mathbf{x}_k - \mathbf{x}^\star\|^2 \approx \frac{c^2\sigma^2}{(2c\mu - 1)k}$ | 突破噪声下限；若 $c < \frac{1}{2\mu}$ 则退化为 $O(k^{-2c\mu})$ |

<!--en:3fe24b99-->
| **凸固定预算** | 固定 $\eta = \frac{D}{G\sqrt{K}}$，平均点 $\bar{\mathbf{x}}_K$ | $\mathbb{E}[f(\bar{\mathbf{x}}_K)] - f^\star \le \frac{DG}{\sqrt{K}}$ | 无需光滑性即达极小极大最优 $O(K^{-1/2})$ |

<!--en:360c82e9-->
| **非凸固定预算** | 固定 $\eta = \sqrt{\frac{2\Delta}{L\sigma^2 K}}$，随机点 $\mathbf{x}_R$ | $\mathbb{E}\|\nabla f(\mathbf{x}_R)\|^2 \le \frac{2L\Delta}{K} + 2\sigma\sqrt{\frac{2L\Delta}{K}}$ | $O(1/\epsilon^4)$ 步内认证近似驻点 |

<!--en:baf08874-->
| **SVRG / SAGA** | $\nabla f_i(\mathbf{x}) - \nabla f_i(\tilde{\mathbf{x}}) + \nabla f(\tilde{\mathbf{x}})$ | 方差 $\le L_{\max}^2\|\mathbf{x} - \tilde{\mathbf{x}}\|^2 \to 0$；线性速率 | 固定 $\eta$ 下消除有限和噪声下限 |
