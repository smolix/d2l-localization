<!--en:7902ddfd-->
# 延伸阅读

<!--en:02430e52-->
本节指向本章之外的进一步内容，其中各个主题的紧迫程度并不相同。有五个主题直接关系到神经网络训练，因此我们将它们放在各自小节的最前面：稳定性边缘、迭代平均、插值、Fisher 矩阵以及鞍点方法。其余主题来自经典优化与数值分析，随后列出通用教材、课程与综述；:numref:`sec_optimization-further-reading` 综述了训练的实践层面。本书其余部分都不依赖本节，请按需选择性浏览。

<!--en:7edc1d9b-->
## 梯度方法

<!--en:192ccab0-->
### 稳定性边缘处的自稳定

<!--en:15ea91fa-->
当你用全批量梯度下降训练神经网络时，会发生一件出人意料的现象：损失的锐度（其最大 Hessian 特征值）会一路攀升至稳定上限 $2/\eta$，然后就在该上限附近徘徊而非发散 :cite:`Cohen.Kaur.Li.ea.2021`。:numref:`subsec_mdl-edge-of-stability` 中的二次模型解释了这一行为的前半段，说明为何一旦锐度跨过 $2/\eta$，最大特征模态就会增长；但纯粹的二次模型预测无界发散，无法解释究竟是什么把锐度拉了回来。:citet:`Damian.Nichani.Lee.2023` 通过在泰勒展开中仅仅多保留一项——沿最大特征向量的三次项——解开了这一谜题。一旦沿该方向积聚起振荡，这种三次耦合就会把迭代点推向锐度本身梯度的反方向，从而将锐度重新压回 $2/\eta$ 以下，让振荡平息，直至下一轮循环重启。若没有三次项，振荡便会毫无节制地增长。

<!--en:949ee687-->
### 最优多项式与共轭梯度

<!--en:17086891-->
考虑最小化特征值位于 $[\mu, L]$、极小值点为 $\mathbf{0}$ 的二次函数 $f = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$。任何第 $k$ 步停留在迄今所见梯度张成空间内的一阶方法，都会产出形如 $\mathbf{x}_k = p_k(\mathbf{A})\mathbf{x}_0$ 的迭代点，其中 $p_k$ 是次数不超过 $k$ 且满足 $p_k(0) = 1$ 的多项式。从这一视角看，在二次函数上设计快速梯度方法等价于挑选一个在整个区间 $[\mu, L]$ 上尽可能小的多项式。在整个区间上取到最小最大值的多项式是缩放后的 Chebyshev 多项式，其峰值为 $2\rho^k/(1 + \rho^{2k}) \approx 2\rho^k$，收缩因子恰好就是重球动量中出现过的 $\rho = (\sqrt\kappa - 1)/(\sqrt\kappa + 1)$（:numref:`subsec_mdl-momentum-acceleration`）。当维度 $d$ 远大于 $k$ 时，特征值可以铺满整个区间，因此该族中没有任何方法能超越这一最坏情况速率。共轭梯度法在实践中表现得还要更好：每一步它都会针对*实际的*矩阵 $\mathbf{A}$ 与起点 $\mathbf{x}_0$ 自动找到使 $f$ 最小的多项式，完全无需预先知道 $\mu$ 或 $L$，且在精确算术下至多 $d$ 步即终止。:citet:`Nocedal.Wright.2006`（第 5 章）推导了标准共轭梯度法及其预处理变体。

<!--en:35b51398-->
### 半定规划认证的收敛速率

<!--en:085b6ec1-->
手工证明紧收敛速率向来极其精细。我们在 :numref:`subsec_mdl-convergence-rates` 中的手工证明给出了每步收缩因子 $1 - \mu/L$，而该节引用了精确因子 $(1 - \mu/L)^2$，将所需步数削减了一半。这一更紧的界来自名为*性能估计*（performance estimation）的技术。:citet:`Drori.Teboulle.2014` 不再靠手工寻找巧妙的代数技巧，而是把算法在所有 $L$-光滑凸函数上的最坏情况性能表述为迭代点与梯度的 Gram 矩阵（所有两两内积构成的表格）上的优化问题。对该问题求界导向一个小型半定规划，其对偶解直接给出可供人工核验的严格证明。:citet:`Taylor.Hendrickx.Glineur.2018` 正是用这种方法求得了平方因子。从控制论视角出发，:citet:`Lessard.Recht.Packard.2016` 将梯度视作线性动力系统中仅受 $\mu$ 与 $L$ 约束的未知非线性环节，用一个规模与迭代步数无关的半定规划来认证收敛速率。令人惊叹的是，同一套工具还能发掘反例：他们正是借此发现了使重球动量无法收敛的函数（:numref:`subsec_mdl-momentum-acceleration`）。

<!--en:eaaf3ff2-->
## 随机与自适应方法

<!--en:3b625f59-->
### 常步长下的迭代平均

<!--en:34a54772-->
正如我们在 :numref:`subsec_mdl-stochastic-gradients` 中所见，常步长 SGD 会停留在与步长 $\eta$ 成正比的噪声下限中。随时间衰减 $\eta$ 虽然消除了这一噪声下限，但也拖慢了后期进展并使调度对调参高度敏感。对迭代点取平均提供了一条更干净的出路：单个迭代点继续在极小值点附近跳动，而它们的运行平均则抵消了零均值噪声。:citet:`Polyak.Juditsky.1992` 证明，对衰减慢于 $1/k$ 的步长所得迭代点取平均可达到渐近最优协方差。对于最小二乘问题，:citet:`Bach.Moulines.2013` 更进一步证明，*常步长*本身就已经足够：即便没有强凸性，平均迭代点在经过 $n$ 个样本后仍能达到 $1/n$ 量级的误差。

<!--en:d7549745-->
### 插值

<!--en:1535d3a4-->
经典随机优化假设各个训练样本在最优点处朝相互冲突的方向拉扯参数，从而产生无法避免的噪声下限。现代过参数化神经网络往往运行在截然不同的机制下：当模型精确拟合每一个训练样本时，每个单样本梯度在极小值点处均归零。此时噪声下限消失，在强凸损失上常步长 SGD 无需任何方差缩减即可线性收敛（:numref:`sec_mdl-variance-reduction`）。:citet:`Ma.Bassily.Belkin.2018` 针对最小二乘分析了这一插值机制，并刻画了超过后增大批量不再加速训练的临界批量大小；耐人寻味的是，该阈值由单样本曲率与全批量曲率之比而非梯度噪声决定。在相关的*强增长条件*（梯度方差与全梯度平方范数成比例缩小）下，SGD 甚至可以加速到匹敌动量方法的速率 :cite:`Vaswani.Bach.Schmidt.2019`。

<!--en:dda69add-->
### Fisher 矩阵与 Gauss–Newton 矩阵

<!--en:a1e581a9-->
K-FAC（:numref:`subsec_mdl-preconditioning-ladder`）等二阶近似方法旨在逼近 Fisher 信息矩阵 $\mathbf{F} = \mathbb{E}[\nabla\log p\,\nabla\log p^\top]$，其中期望从模型自身的预测分布中采样标签 :cite:`Amari.1998,Martens.Grosse.2015`。对于 softmax 交叉熵与平方误差等标准损失，$\mathbf{F}$ 与 Gauss–Newton 矩阵 $\mathbf{J}^\top\mathbf{H}_{\mathrm{out}}\mathbf{J}$ 完全重合，其中 $\mathbf{H}_{\mathrm{out}}$ 是损失关于网络输出的 Hessian 矩阵。更一般地，只要网络输出参数化了指数族似然的自然参数，这一恒等式就成立（:numref:`sec_mdl-exponential-family`）。实践中的一个常见陷阱是改用*经验* Fisher 矩阵——它在数据集真实标签而非模型采样标签上对同一外积取平均。虽然计算更便宜且在代码库中常被标作“Fisher”，但它一般既不等于真正的 Fisher 矩阵，也不等于 Gauss–Newton 矩阵 :cite:`Martens.2020`。

<!--en:afea960d-->
### 镜像下降

<!--en:e4c6580f-->
在 AdaGrad 的度量视角（:numref:`subsec_mdl-per-coordinate`）下，步长是用二次欧氏范数度量的。这种几何契合 $\mathbb{R}^d$ 等各方向平权的无约束空间，但在概率单纯形上却显得笨拙——坐标必须保持非负且和为一，乘法更新远比加法更新自然。镜像下降（mirror descent）通过在梯度步的近端形式中用 Bregman 散度 $D_\phi(\mathbf{x}, \mathbf{y}) = \phi(\mathbf{x}) - \phi(\mathbf{y}) - \nabla\phi(\mathbf{y})^\top(\mathbf{x} - \mathbf{y})$ 替换平方距离 $\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$，使梯度下降适应约束空间的几何 :cite:`Nemirovski.Yudin.1983,Beck.Teboulle.2003`。选取 $\phi$ 为负熵会把更新变为指数梯度法则 $x_i \leftarrow x_i e^{-\eta g_i} / \sum_j x_j e^{-\eta g_j}$。当梯度逐坐标有界时，这一选择将 $d$ 维单纯形上 :numref:`subsec_mdl-per-coordinate` 所定义的遗憾从投影梯度下降的 $\sqrt{d}$ 标度改善为温和得多的 $\sqrt{\log d}$。

<!--en:6cf784ca-->
## 约束与对偶

<!--en:ee84a291-->
### 鞍点方法

<!--en:4952e533-->
我们在拉格朗日对偶中遇到的鞍点（:numref:`subsec_mdl-strong-duality`）也直接作为双人博弈（包括 GAN 训练，见 :numref:`sec_basic_gan`）的均衡点出现。遗憾的是，对一方做梯度下降同时对另一方做梯度上升的朴素策略表现糟糕：在简单的双线性博弈 $xy$ 上，它对任意正步长都会从鞍点向外螺旋发散（练习 :exref:`ex_mdl-lagrangian-duality-descent-ascent`）。外梯度法（extragradient method）通过向前窥探打破了这种螺旋：它先走一步试探步，在该前瞻点计算梯度，再将此梯度应用到原迭代点上。在梯度 Lipschitz 连续的凸–凹问题上，其平均迭代点以 $O(1/k)$ 速率收敛 :cite:`Nemirovski.2004`。乐观方法（optimistic methods）则将上一步的梯度复用为试探梯度的廉价代理，以一半的梯度计算代价达到类似的稳定效果，:citet:`Daskalakis.Ilyas.Syrgkanis.ea.2018` 成功将这一思路用于稳定 GAN 训练。

<!--en:abb5d03e-->
### 问题类别与内点法

<!--en:f31a59a4-->
我们在 :numref:`subsec_mdl-worked-duals` 中手工求解的对偶问题是二次规划，它位于凸优化问题类别的标准嵌套层级之中：线性规划、二次规划、二阶锥规划以及半定规划。现代内点法能够在多项式时间内将上述所有类别求解至高精度。它们不直接处理不等式 $g_i(\mathbf{x}) \le 0$，而是向目标添加光滑对数障碍 $-\tfrac1s\sum_i \log(-g_i(\mathbf{x}))$，随着 $s$ 增大追踪无约束极小值点，沿*中心路径*（central path）逼近边界。在这条路径的每一点上，量 $-1/(s\,g_i(\mathbf{x}))$ 自动构成对偶可行乘子，为 $m$ 条约束认证了 $m/s$ 的对偶间隙。这相当于 :numref:`sec_mdl-lagrangian-duality` 中我们手工构造的最优性凭证的自动化版本 :cite:`Boyd.Vandenberghe.2004,Nesterov.2018`。

<!--en:26a2b22f-->
### 算子分裂与 ADMM

<!--en:e35817f6-->
:numref:`subsec_mdl-proximal-operators` 中的近端梯度步处理一个光滑损失加上单个简单非光滑惩罚。许多结构化问题则具有复合形式 $\min_{\mathbf{x}} f(\mathbf{x}) + h(\mathbf{A}\mathbf{x})$，其中两项均凸且可能非光滑；其 Fenchel 对偶为 $\max_{\mathbf{y}} -f^*(-\mathbf{A}^\top\mathbf{y}) - h^*(\mathbf{y})$ :cite:`Rockafellar.1970`。为了解耦这两项以便分别处理，我们引入辅助变量 $\mathbf{z} = \mathbf{A}\mathbf{x}$，并向拉格朗日函数添加二次惩罚 $\tfrac{\tau}{2}\|\mathbf{A}\mathbf{x} - \mathbf{z}\|^2$。交替地先对 $\mathbf{x}$ 最小化，再对 $\mathbf{z}$ 最小化（归结为对 $h$ 的一步近端算子），最后对 $\mathbf{y}$ 执行一步对偶上升，即得交替方向乘子法（ADMM），它对任意 $\tau > 0$ 均收敛。:citet:`Boyd.Parikh.Chu.ea.2011` 展示了这种分裂如何自然地将大型优化问题分布到多台机器上，而 :citet:`Parikh.Boyd.2014` 为常见正则化项与约束提供了一份实用的闭式近端算子目录。

<!--en:a5d96aa1-->
### Frank–Wolfe 方法

<!--en:023bffd4-->
投影梯度下降要求在每次迭代时投影到约束集上。这对于盒约束或 $\ell_2$ 球毫不费力，但在核范数球（奇异值之和不超过给定界的矩阵集合）上，单次投影就需要一次完整 SVD。Frank–Wolfe 方法 :cite:`Frank.Wolfe.1956` 彻底避免投影，改为在约束集上最小化目标函数的线性近似：求 $\mathbf{s}_k = \operatorname{argmin}_{\mathbf{s} \in C} \nabla f(\mathbf{x}_k)^\top\mathbf{s}$，并取步长 $\gamma_k = 2/(k + 2)$ 的凸组合 $\mathbf{x}_{k+1} = (1 - \gamma_k)\mathbf{x}_k + \gamma_k\mathbf{s}_k$。在核范数球上，这一线性子问题只需梯度的一对最大奇异向量；在概率单纯形上，它归结为找出单个最小坐标。该方法在直径为 $D$ 的集合上以 $O(LD^2/k)$ 速率收敛，且作为额外红利，量 $\nabla f(\mathbf{x}_k)^\top(\mathbf{x}_k - \mathbf{s}_k)$ 无需额外计算即可在每一步给出 $f(\mathbf{x}_k) - f^\star$ 的上界 :cite:`Jaggi.2013`。

<!--en:a567f2b2-->
## 浮点算术

<!--en:ae19a077-->
### 概率舍入误差分析

<!--en:0c9c491c-->
:numref:`subsec_mdl-catastrophic-cancellation` 中的最坏情况求和界在顺序累加 $n$ 项时按 $nu$ 线性增长，但实践中测得的舍入误差通常小得多。原因在于最坏情况分析假设每一次舍入误差都朝同一个对抗方向推动。:citet:`Higham.Mary.2019` 转而将各次舍入误差建模为独立、零均值随机变量，证明了以高概率成立的 $\sqrt{n}\,u$ 量级误差界，与实验中常见的随机游走抵消现象吻合。同样重要的是，他们的分析阐明了乐观的 $\sqrt{n}\,u$ 行为何时失效：每当舍入误差高度相关时——正如该小节累加 $10^7$ 个 $0.1$ 那样，连续很长一段加法都朝同一方向舍入。

<!--en:8f03209a-->
### 增长因子与迭代精化

<!--en:9bbef36c-->
在 :numref:`subsec_mdl-conditioning-revisited` 中，我们指出带部分主元的 LU 分解在实践中后向稳定。严格来说，其后向误差由 $n$ 的低次多项式乘以 $\rho_n u$ 界定，其中*增长因子* $\rho_n$ 度量消元过程中产生的最大中间元素与 $\mathbf{A}$ 最大元素之比。在最坏情况下，Wilkinson 著名的病态矩阵会将 $\rho_n$ 一路推高至 $2^{n-1}$。然而对实际计算中遇到的几乎所有矩阵，$\rho_n$ 都保持温和；若需要铁板钉钉的保证，QR 分解以约两倍的算术代价彻底消除了指数增长 :cite:`Higham.2002,Trefethen.Bau.1997`。为了不必处处付出双精度代价就能恢复高精度，混合精度迭代精化以低代价在 fp32 中分解 $\mathbf{A}$、在 fp64 中计算残差，并用低精度因子求解修正量；:numref:`sec_mdl-numerical-stability-conditioning` 的最后一道练习确定了在基础循环停滞之前 $\mathbf{A}$ 究竟可以病态到何种程度。若改将低精度因子用作一般线性系统迭代求解器 GMRES 内部的预条件子，则可将混合精度精化推广到病态严重得多的矩阵 :cite:`Carson.Higham.2018`。

<!--en:06ac78b6-->
## 通用优化资源

<!--en:f3e47eb0-->
**教材**

<!--en:416818bc-->
- [Convex Optimization — Boyd & Vandenberghe](https://web.stanford.edu/~boyd/cvxbook/)：凸集与凸函数、对偶性及内点法，附免费 [PDF](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf)；是 :numref:`sec_mdl-convexity`、:numref:`sec_mdl-constrained-optimization-duality` 与 :numref:`sec_mdl-lagrangian-duality` 的核心参考书。

<!--en:3bf8eea1-->
- [Numerical Optimization — Nocedal & Wright（第 2 版，Springer）](https://doi.org/10.1007/978-0-387-40065-5)：线搜索、信赖域、拟牛顿与共轭梯度法以及约束优化，比 :numref:`sec_mdl-gradient-based-optimization`、:numref:`sec_mdl-curvature-methods` 与 :numref:`sec_mdl-constrained-optimization-duality` 更为深入。

<!--en:520d06d2-->
- [Lectures on Convex Optimization — Nesterov（第 2 版，Springer）](https://doi.org/10.1007/978-3-319-91578-4)：复杂度界与加速一阶方法，包含 :numref:`sec_mdl-gradient-based-optimization` 与 :numref:`sec_mdl-convexity` 所引用的一般性证明。

<!--en:27dd5000-->
- [Optimization for Data Analysis — Wright & Recht（Cambridge, 2022）](https://www.cambridge.org/core/books/optimization-for-data-analysis/C02C3708905D236AA354D1CE1739A6A2)：面向数据分析的梯度、加速、随机与坐标方法，与 :numref:`sec_mdl-gradient-based-optimization` 至 :numref:`sec_mdl-adaptive-stochastic-methods` 配套。

<!--en:59b32a2b-->
- [Accuracy and Stability of Numerical Algorithms — Higham（第 2 版，SIAM）](https://doi.org/10.1137/1.9780898718027)：舍入误差分析、求和以及线性系统与最小二乘的条件数（:numref:`sec_mdl-numerical-stability-conditioning`）。

<!--en:83560036-->
- [Mathematics for Machine Learning — Deisenroth, Faisal & Ong](https://mml-book.github.io/)：关于梯度下降、约束优化与凸性的免费自包含章节。

<!--en:b3edb95b-->
**课程与视频讲座**

<!--en:f47090d9-->
- [Stanford EE364a: Convex Optimization I — Boyd](https://web.stanford.edu/class/ee364a/)：Boyd & Vandenberghe 教材配套课件、作业与软件，附 [2023 年课程视频](https://www.youtube.com/playlist?list=PLoROMvodv4rMJqxxviPa4AmDClvcbHi6h)（:numref:`sec_mdl-convexity`、:numref:`sec_mdl-lagrangian-duality`）。

<!--en:f78d1b4d-->
- [CMU 10-725: Convex Optimization — Tibshirani](https://www.stat.cmu.edu/~ryantibs/convexopt/)：面向机器学习的课件与课堂笔记，涵盖次梯度、近端与随机方法、对偶性及 ADMM，附 [2016 年秋季课程视频](https://www.youtube.com/playlist?list=PLjbUi5mgii6AVdvImLB9-Hako68p9MpIC)（:numref:`sec_mdl-stochastic-gradient-methods`、:numref:`sec_mdl-constrained-optimization-duality`、:numref:`sec_mdl-lagrangian-duality`）。

<!--en:ec1d8b8a-->
**教程、笔记与综述**

<!--en:acdfd421-->
- [Why Momentum Really Works — Goh（Distill）](https://distill.pub/2017/momentum/)：凸二次函数上动量方法的交互式图示（:numref:`subsec_mdl-momentum-acceleration`）。

<!--en:698eab79-->
- [Optimization Methods for Large-Scale Machine Learning — Bottou, Curtis & Nocedal](https://arxiv.org/abs/1606.04838)：大规模学习中随机梯度方法的理论综述（:numref:`sec_mdl-stochastic-gradient-methods`）。

<!--en:444c6f03-->
- [An overview of gradient descent optimization algorithms — Ruder](https://www.ruder.io/optimizing-gradient-descent/)：动量、Nesterov 加速、AdaGrad、RMSProp 与 Adam 的并排综述（:numref:`sec_mdl-adaptive-stochastic-methods`）。

<!--en:8f9c5162-->
- [What Every Computer Scientist Should Know About Floating-Point Arithmetic — Goldberg](https://doi.org/10.1145/103162.103163)：IEEE 浮点格式、舍入与抵消（:numref:`sec_mdl-numerical-stability-conditioning`）。

<!--en:1370a5e9-->
- [Optimization (Chapter 5), Patterns, Predictions, and Actions — Hardt & Recht](https://mlstory.org/optimization.html)：监督学习中优化问题的精炼论述（:numref:`sec_mdl-gradient-based-optimization`、:numref:`sec_mdl-stochastic-gradient-methods`）。

<!--en:cce82a9e-->
[讨论](https://d2l.discourse.group/t/36861)
