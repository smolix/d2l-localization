<!--en:03f9ff0c-->
# 权重衰减

<!--en:d2c240c4-->
在 :numref:`sec_generalization_basics` 中，我们用最直接的方式控制模型复杂度：改变多项式特征的离散个数 $k + 1$。然而，离散的特征选择很快就会遇到瓶颈。在包含数百甚至数千个特征的高维问题中，可能的特征子集多达 $2^d$ 个；更糟糕的是，前面看到，多项式模型过拟合时，权重 $w_j$ 会暴涨到数百万甚至更大，以便让近乎共线的特征彼此抵消。

<!--en:5617c51f-->
为了在最简单的双特征情形下看清这一核心病态，假设我们用并排放置的两个带噪声温度计读数 $x_1$ 和 $x_2$ 预测室温，每个读数都等于真实温度加上微小的独立噪声扰动。考虑两个权重之和为 $2$ 的线性模型：

<!--en:302b7fd5-->
- **模型 A** 设 $\mathbf{w} = (1, 1)^\top$，对两个传感器取平均，将传感器噪声方差减半。

<!--en:64d1378c-->
- **模型 B** 设 $\mathbf{w} = (501, -499)^\top$。只要两个温度计读数一致，$501 x_1 - 499 x_2 = 2 x_1$ 就会给出相同的平均值，但两个传感器之间任何微小的差异 $x_1 - x_2$ 都会被放大 $500$ 倍。

<!--en:248ab259-->
在较小的训练样本上，若 $x_1 - x_2$ 碰巧与标签噪声略有相关，无正则化的最小二乘法就会选择 $(501, -499)^\top$ 来略微压低训练误差，却会在新读数上表现极差。怎样才能在保留全部 $d$ 个特征的同时，防止权重在难以确定的方向上急剧膨胀？

<!--en:62a4fbf6-->
经典解法在统计学中称为*岭回归*（ridge regression）或 *Tikhonov 正则化*（Tikhonov regularization）:cite:`Hoerl.Kennard.1970,tikhonov1977solutions`，在深度学习中称为*权重衰减*（weight decay），它直接在损失函数中加入关于欧氏范数平方 $\|\mathbf{w}\|_2^2$ 的光滑惩罚项。本节将从四个互补视角（带惩罚的优化、SGD 中的每步乘法衰减、贝叶斯高斯先验，以及沿 $\mathbf{X}^\top\mathbf{X}$ 特征向量的谱收缩）推导权重衰减，并在四个框架中分别给出从零开始实现和简洁实现。

<!--en:25b1b282-->
## 范数惩罚

<!--en:a655a4ce-->
### 带惩罚的损失函数

<!--en:aabc9f3c-->
与其限制特征数量，不如对权重向量的 $\ell_2$ 范数平方 $\|\mathbf{w}\|_2^2 = \sum_{j=1}^d w_j^2$ 施加惩罚，以控制线性模型的有效容量。将这一惩罚项乘以非负的*正则化常数*（regularization constant）$\lambda \geq 0$ 加到均方误差损失 $L(\mathbf{w}, b)$ 上，即得到正则化目标函数：

<!--en:1876425b-->
同样地，系数 $\frac{1}{2}$ 在对 $\|\mathbf{w}\|_2^2$ 求导时恰好消去因子 $2$。注意 :eqref:`eq_wd-objective` 的三条基本性质：

<!--en:4eb7520a-->
1. **通过 $\lambda$ 权衡**：设 $\lambda = 0$ 即可恢复无正则化的最小二乘法；增大 $\lambda$ 会对大权重施加更重的惩罚，将 $\mathbf{w}$ 拉向 $\mathbf{0}$（当 $\lambda \to \infty$ 时有 $\mathbf{w} \to \mathbf{0}$）。

<!--en:ea57fc3f-->
2. **为何不对偏置 $b$ 施加惩罚**：偏置 $b$ 仅平移平均输出水平以匹配目标 $y$ 的均值；如果目标 $y$ 以开尔文而非摄氏度计量，将 $b$ 向零收缩会使每个预测都偏向零，却完全不会降低模型对输入扰动的敏感度。

<!--en:73450303-->
3. **特征尺度至关重要**：由于 $\sum_j w_j^2$ 直接对各坐标的系数平方求和，把某个特征从米换算成毫米会使其权重 $w_j$ 除以 $1{,}000$，从而将其惩罚贡献缩小为原来的 $10^6$ 分之一。实践中，通常先将特征标准化到可比尺度（零均值、单位方差），再施加各向同性的 $\|\mathbf{w}\|_2^2$ 惩罚。

<!--en:a4462d77-->
为什么要惩罚 $\ell_2$ 范数平方？在双温度计例子中，$(1, 1)^\top$ 对应的 $\|\mathbf{w}\|_2^2 = 2$，而 $(501, -499)^\top$ 对应的 $\|\mathbf{w}\|_2^2 = 500{,}002$，因此哪怕是很小的 $\lambda > 0$，也会强烈倾向于对两个传感器取平均而非相减。

<!--en:b540d608-->
### 梯度更新步中的权重衰减

<!--en:6d47223b-->
惩罚项 $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$ 如何改变小批量 SGD 的更新规则？由于 $\nabla_{\mathbf{w}}\left(\frac{\lambda}{2}\|\mathbf{w}\|_2^2\right) = \lambda \mathbf{w}$，带惩罚的梯度更新步为

<!--en:64f716a8-->
看右式第一项：**在迈出常规的数据梯度步 $-\eta\,\partial L / \partial \mathbf{w}$ 之前，我们先将权重向量乘以 $(1 - \eta\lambda) < 1$，在每次更新时将其向零略微收缩（“衰减”）**。正是这个乘法收缩因子 $(1 - \eta\lambda)$，让深度学习实践者将 $\ell_2$ 正则化称为*权重衰减*。（对于普通 SGD，在损失中添加 $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$ 与按 $(1 - \eta\lambda)$ 衰减权重在代数上完全等价；而对于 :numref:`chap_optimization` 中的 Adam 等自适应优化器，将乘法权重衰减解耦出来的 *AdamW* 则会带来重要差别。）

<!--en:1d00da26-->
### $\ell_1$ 惩罚与稀疏性

<!--en:3cd5388f-->
如果把 $\ell_2$ 范数平方 $\|\mathbf{w}\|_2^2 = \sum_j w_j^2$ 换成 $\ell_1$ 范数 $\|\mathbf{w}\|_1 = \sum_j |w_j|$（统计学中称为 *Lasso* :cite:`Tibshirani.1996`），会发生什么？对比两者的约束集几何形状（:numref:`fig_ridge_geometry`）即可看出显著差异。在 $\|\mathbf{w}\|_2^2 \leq r^2$ 约束下最小化数据损失 $L(\mathbf{w})$，相当于在光滑圆盘（或 $\mathbb{R}^d$ 中的球体）内搜索，椭圆损失等高线几乎总是在*每个*坐标 $w_j$ 都较小但非零的点处与边界相切。相比之下，在 $\|\mathbf{w}\|_1 \leq r$ 约束下最小化 $L(\mathbf{w})$，相当于在带尖角的菱形（交叉多胞体）内搜索，其顶点正好落在坐标轴上。椭圆损失等高线往往先碰到某个尖角，从而将许多坐标 $w_j$ 设为*精确的零*，实现自动特征选择（*稀疏性*，sparsity）。

<!--en:62e1b98b-->
![$\ell_2$ 岭回归（左）与 $\ell_1$ Lasso 回归（右）的约束几何。从无正则化极小点 $\hat{\mathbf{w}}$ 向外扩展的数据损失 $L(\mathbf{w})$ 椭圆等高线，通常在远离坐标轴处与光滑的 $\ell_2$ 圆相切（使两个权重均非零），却常常先撞上 $\ell_1$ 菱形落在坐标轴上的尖角（令 $w_2 = 0$）。](../img/mdl-linreg-ridge-geometry.svg)

<!--en:90e0766f-->
### 权重上的高斯先验

<!--en:ff0dd985-->
正如 :numref:`subsec_normal_distribution_and_squared_loss` 中高斯观测噪声下的最大似然导出了平方数据损失，贝叶斯统计也为权重衰减提供了同样简洁的概率解释。假设在观测任何数据之前，我们对权重施加各向同性的零均值高斯*先验分布*（prior distribution），即各分量独立满足 $w_j \sim \mathcal{N}(0, \tau^2)$，于是 $p(\mathbf{w}) \propto \exp(-\|\mathbf{w}\|_2^2 / (2\tau^2))$，同时标签满足 $y \mid \mathbf{x}, \mathbf{w}, b \sim \mathcal{N}(\mathbf{w}^\top\mathbf{x} + b, \sigma^2)$。

<!--en:8a07b62f-->
由贝叶斯定理，最大化*后验密度*（posterior density）$p(\mathbf{w} \mid \mathbf{X}, \mathbf{y}) \propto p(\mathbf{y} \mid \mathbf{X}, \mathbf{w}, b)\,p(\mathbf{w})$ 等价于最小化其负对数（*最大后验估计*，maximum a posteriori，MAP）：

<!--en:d0e19a01-->
两边同除以 $n / \sigma^2$，即恢复权重衰减目标函数 :eqref:`eq_wd-objective`，其中 $\lambda = \sigma^2 / (n\tau^2)$。这一比值非常合乎直觉：若先验认为权重更小（$\tau^2$ 更小）或观测噪声更大（$\sigma^2$ 更大），就需要更强的正则化 $\lambda$；而当样本量 $n \to \infty$ 时，惩罚项 $\lambda = \sigma^2 / (n\tau^2) \to 0$，因为充足的数据终将自己说话。

<!--en:d961af34-->
## 从零开始实现权重衰减

<!--en:43535bbc-->
为了看清权重衰减如何挽救一个权重数几乎与训练样本数相当的模型，我们构造一个高维合成回归问题，其中维度 $d = 200$ 接近训练样本量 $n_{\textrm{train}} = 300$。具体地，采样输入 $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{200})$，并按以下公式生成标签：

<!--en:57c56608-->
其中包含 $300$ 个训练样本（小批量大小为 20）和 $1{,}000$ 个验证样本，使用 :numref:`sec_oo-design` 中的 `SyntheticRegressionData` 生成。真实权重 $\mathbf{w}^* = (0.1, \ldots, 0.1)^\top$ 的坐标尺度为 $\tau = 0.1$，且噪声相当大：其标准差 $\sigma = 1$ 与无噪声信号的标准差 $\|\mathbf{w}^*\| = \sqrt{2} \approx 1.4$ 处于同一量级。虽然 300 个样本在理论上足以确定全部 200 个权重，但很快就会看到，它们的许多线性组合只能被非常微弱地约束。

<!--en:72b723fe-->
在开始训练之前，先为验证损失设定两个基准。对于独立标准正态输入 $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ 和噪声 $\epsilon \sim \mathcal{N}(0, \sigma^2)$，参数 $(\mathbf{w}, b^*)$ 处的期望损失等于 $\frac{1}{2}\|\mathbf{w} - \mathbf{w}^*\|_2^2 + \frac{1}{2}\sigma^2$（:numref:`sec_linear_scratch`）。因此，忽略全部 200 个输入、处处预测 $b^*$ 的平凡常值模型，其期望损失为 $\frac{1}{2}(\|\mathbf{w}^*\|^2 + \sigma^2) = \frac{1}{2}(2 + 1) = 1.5$，而真实最优参数 $(\mathbf{w}^*, b^*)$ 达到 $\sigma^2/2 = 0.5$。任何学得的模型都必须明显低于 1.5，这 200 个权重才有意义。

<!--en:c647d9d5-->
### 带惩罚的模型

<!--en:e4a9ef3a-->
定义 `l2_penalty(w)` 返回 $\frac{1}{2}\|\mathbf{w}\|_2^2$：

<!--en:7c914706-->
我们继承 :numref:`sec_oo-design` 中的 `LinearRegressionScratch`（即 :numref:`sec_linear_scratch` 从零实现模型的面向对象版本）。只需修改 `training_step`，使其返回带惩罚的目标函数 :eqref:`eq_wd-objective` 用于求导和优化。关键在于，`validation_step` 仍报告无惩罚的平方损失，从而保证不同 $\lambda$ 下的验证损失可直接比较预测精度。

<!--en:22cdfdb8-->
### 有无惩罚项的训练对比

<!--en:568dc56d-->
下面编写 `train_scratch(lambd, data)`，以学习率 $\eta = 0.05$ 训练 `WeightDecayScratch` 共 50 轮（750 步 SGD），同时绘制训练和验证曲线，并返回拟合好的模型、每轮验证损失以及学得的权重范数 $\|\mathbf{w}\|_2$（作为参照，真实权重向量 $\mathbf{w}^* = (0.1, \ldots, 0.1)^\top \in \mathbb{R}^{200}$ 的范数为 $\|\mathbf{w}^*\|_2 = \sqrt{200 \times 0.1^2} \approx 1.4$）：

<!--en:94afbb21-->
先令 `lambd = 0`，完全禁用正则化。

<!--en:15941bf7-->
训练损失骤降至约 0.2～0.3，远低于真实参数所能达到的 0.5 不可约噪声下界，说明模型正在死记 300 个训练标签中的噪声。与此同时，验证损失在短短两三轮后就触及 0.8～1.0 的最低点，随后稳步攀升，最终通常落在 1.1 到 1.9 之间。训练 50 轮后，这个拥有 200 个权重的模型几乎把早期收益消耗殆尽，往往不比（有时甚至不如）损失为 1.5 的平凡常值模型 $b^*$：这是教科书式的过拟合。为什么验证损失仅在 30 到 45 个梯度步后就如此早地触底？待我们考察梯度下降优先学习权重空间中的哪些方向时，答案便会揭晓。

<!--en:2098c14c-->
接下来开启权重衰减。我们不必盲目猜测 $\lambda$，而是直接套用高斯先验公式：当 $\sigma = 1$、$n = 300$ 且真实权重尺度 $\tau = 0.1$ 时，MAP 估计给出 $\lambda = \sigma^2/(n\tau^2) = \frac{1}{3}$。

<!--en:3e068915-->
此时训练曲线跟踪的是带惩罚的目标函数，稳稳保持在 0.5 以上：惩罚项阻止了模型去追逐训练标签中的噪声。验证损失稳定在约 0.75～1.05 并保持平稳，远低于常值预测器的 1.5 基线，而权重范数也从约 2 收缩到约 1.2，实际上比真实范数 $\|\mathbf{w}^*\| \approx 1.4$ 还*更短*。尽管正则化权重被收缩到小于真实长度，其泛化表现却远胜无正则化权重。

<!--en:346aa533-->
不妨客观评估一下这里的收益。与完整训练 50 轮的无惩罚模型相比，权重衰减将验证损失削减了四分之一到一半。但与在最佳轮次停下的同一无惩罚模型相比，提升并不大：两者都落在约 0.8～1.0。真正的实用差别在于稳定性。权重衰减直接改变了目标函数本身，无论训练多久解都保持良好；而无惩罚训练则必须在某个最佳时机停下，单看训练损失根本无从判断这一时机。为了理解*为什么*正则化和早停都会呈现这种行为，我们来剖析权重向量内部，看看惩罚项究竟去掉了哪些分量。

<!--en:7008eeb7-->
## 沿特征向量的收缩

<!--en:ba87bc4b-->
为什么加上 $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$ 能如此显著地降低验证误差，而不是盲目地把所有权重等比例缩小？在特征协方差矩阵的特征基下考察岭回归目标函数的精确极小点，就能给出闭式解答。

<!--en:89d8783c-->
### 岭估计量

<!--en:b2d9375f-->
假设特征和标签均已中心化，从而 $b = 0$，将岭回归目标函数 :eqref:`eq_wd-objective` 写成矩阵形式：

<!--en:bdbbe0c5-->
令梯度 $\nabla_{\mathbf{w}} L_{\lambda}(\mathbf{w}) = \frac{1}{n}\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y}) + \lambda \mathbf{w} = \mathbf{0}$，得到正则化正规方程：

<!--en:a04b02fa-->
由此立刻可见一个代数后果：即使 $\mathbf{X}^\top\mathbf{X}$ 奇异（只要样本数少于特征数就会如此；当 $n = 20$、$d = 200$ 时，$\mathbf{X}^\top\mathbf{X}$ 有 180 个零特征值，见练习 :exref:`ex_weight-decay-more-weights`），对任意 $\lambda > 0$ 加上 $n\lambda\mathbf{I}$ 都会将每个特征值上移 $n\lambda > 0$，使 $\mathbf{X}^\top\mathbf{X} + n\lambda\mathbf{I}$ 严格正定且可逆。

<!--en:405eb427-->
### 收缩因子

<!--en:34461345-->
为了看清 :eqref:`eq_wd-ridge-normal` 在特征空间各方向上的作用，设 $\mathbf{S} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ 为特征的 $d \times d$ 样本二阶矩（协方差）矩阵。由于 $\mathbf{S}$ 对称半正定（:numref:`sec_linear-algebra`），它具有标准正交特征分解 $\mathbf{S} = \sum_{j=1}^d \mu_j \mathbf{v}_j \mathbf{v}_j^\top$，其中特征值满足 $\mu_1 \geq \mu_2 \geq \cdots \geq \mu_d \geq 0$，特征向量 $\mathbf{v}_1, \ldots, \mathbf{v}_d$ 标准正交。这里 $\mu_j = \frac{1}{n}\|\mathbf{X}\mathbf{v}_j\|_2^2$ 度量了训练输入沿方向 $\mathbf{v}_j$ 的经验方差（离散程度）。

<!--en:35373209-->
在这组特征基下，$\mathbf{S}$ 作用于 $\mathbf{v}_j$ 相当于乘以 $\mu_j$，而 $(\mathbf{S} + \lambda\mathbf{I})^{-1}$ 作用于 $\mathbf{v}_j$ 相当于除以 $\mu_j + \lambda$。只要 $\mu_j > 0$，将岭估计分量 $\mathbf{v}_j^\top \hat{\mathbf{w}}_{\lambda}$ 与无正则化最小二乘分量 $\mathbf{v}_j^\top \hat{\mathbf{w}}_0$ 对比即可得到

<!--en:1d54113c-->
每个特征方向 $\mathbf{v}_j$ 都乘以各自的*收缩因子*（shrinkage factor，:numref:`fig_ridge_shrinkage`）：

<!--en:393d6b6f-->
![特征值为 $\mu$ 的特征向量方向上，岭收缩因子 $\mu / (\mu + \lambda)$ 随正则化常数 $\lambda$（对数坐标）的变化。当 $\lambda \ll \mu$ 时，由数据充分确定的方向几乎不受影响；当 $\lambda \gg \mu$ 时，该方向被强烈收缩至零；在 $\lambda = \mu$ 处因子恰好为 $\frac{1}{2}$（圆点）。对任意 $\lambda > 0$，$\mu = 0$ 的方向均被置零（虚线）。](../img/mdl-linreg-ridge-shrinkage.svg)

<!--en:e71d251e-->
这正是岭回归的奥秘所在：**权重衰减并非均匀收缩，而是方差自适应的方向滤波**。

<!--en:a1f86f4a-->
- 沿数据变化丰富的**充分确定方向**（$\mu_j \gg \lambda$），斜率被观测数据牢牢锁定，收缩因子 $\mu_j / (\mu_j + \lambda) \approx 1$ 几乎不改变最小二乘估计。

<!--en:ce283d24-->
- 沿数据几乎不变的**难以确定方向**（$\mu_j \ll \lambda$），例如两个近乎一致的温度计之差 $x_1 - x_2$，无正则化最小二乘法将噪声除以极小的 $\mu_j$ 导致估计爆炸（系数方差为 $\sigma^2 / (n \mu_j)$），而岭回归乘以 $\mu_j / (\mu_j + \lambda) \approx \mu_j / \lambda \ll 1$，从而抑制噪声分量。

<!--en:fe31a261-->
- 沿**未观测到的零空间方向**（$\mu_j = 0$），岭回归直接将该权重分量置为 $0$。

<!--en:b5c33d76-->
### 数据所确定的方向

<!--en:867f67b7-->
下面在 $d = 200$ 的数据集 `data` 上验证这幅谱图景。先计算 300 个训练输入对应的 $\mathbf{S} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ 的特征值 $\mu_j$（未中心化，对谱几乎无影响）以及 $\lambda = \frac{1}{3}$ 时的收缩因子。与 :numref:`sec_linear-algebra` 一样，`eigh` 按升序返回特征值，并以第二个输出的各列作为特征向量。我们还统计低于 $\lambda$ 的特征值个数，这些正是岭回归削去超过一半最小二乘坐标的难以确定方向：

<!--en:c00fdb38-->
所有特征值均不为零：300 个样本足以张成权重空间的全部 200 个维度。但数据对不同方向的约束松紧悬殊。特征值跨越近两个数量级，从百分之几一直到约 3.2，其中约四分之一（50 到 60 个方向）落在 $\lambda = \frac{1}{3}$ 以下。对应的收缩因子介于约 0.1 到 0.9 之间。它们的和定义了*有效参数量*（effective number of parameters）$\textrm{df}(\lambda) = \sum_j \mu_j/(\mu_j + \lambda)$，此处 $\textrm{df}(\frac{1}{3}) \approx 127$：在 200 个原始权重中，正则化模型的表现相当于只拥有约 127 个有效参数。

<!--en:ab762a42-->
极小的特征值究竟会给最小二乘法造成多大破坏？沿特征向量 $\mathbf{v}_j$，标签噪声向 $\frac{1}{n}\mathbf{v}_j^\top\mathbf{X}^\top\mathbf{y}$ 注入了 $\frac{1}{n}(\mathbf{X}\mathbf{v}_j)^\top\boldsymbol{\epsilon}$，其标准差为 $\sigma\sqrt{\mu_j/n}$（因为 $\|\mathbf{X}\mathbf{v}_j\|^2 = n\mu_j$）。最小二乘法除以 $\mu_j$ 后，坐标 $\mathbf{v}_j^\top\hat{\mathbf{w}}_0$ 会偏移约 $\sigma/\sqrt{n\mu_j}$：$\mu_j = 1$ 时仅约 0.06，而 $\mu_j = 0.04$ 时竟高达 0.3。由于真实坐标的量级仅约 $\|\mathbf{w}^*\|/\sqrt{200} = 0.1$，最小特征值方向上的最小二乘估计完全被噪声淹没。与此同时，验证输入服从各向同性标准正态分布，由 $\|\mathbf{w} - \mathbf{w}^*\|_2^2 = \sum_j c_j^2$ 的正交不变性可知，沿 $\mathbf{v}_j$ 的误差 $c_j$ 无论 $\mu_j$ 大小都会使期望验证损失增加 $c_j^2/2$。下面把两个已训练模型的参数误差 $\mathbf{w} - \mathbf{w}^*$ 直接投影到特征向量上（`V.T @ (w - w_star)`），对比 $k$ 个难以确定方向与其余方向上累积的总平方误差：

<!--en:97e1e654-->
这组分解结果道出了一切。不加正则化时，约四分之一的特征向量就占了总参数平方误差的一半以上：通常在 0.8 到 2.2 之间，而其余所有方向加起来只有约 0.5。开启权重衰减后，难以确定方向上的误差缩小到原来的二分之一到六分之一，其余方向也略有下降，两组各自仅剩约 0.3 到 0.5。即便在较易确定的方向上，标签噪声相对于真实坐标也不可忽视，因此按 0.5～0.9 收缩依然去掉的噪声多于信号。做个快速合理性检查：总参数平方误差的一半加上 $\sigma^2/2 = 0.5$，与两次运行观测到的验证损失大致吻合。实质上，权重衰减在约五十个病态方向上同时完成了它在双温度计差值方向 $x_1 - x_2$ 上所做的选择性抑制。

<!--en:b41b9fdf-->
这一谱视角也解开了前文留下的谜团：为何无惩罚训练仅在两三轮后就达到最低验证损失？在无惩罚损失上，每个梯度步都将沿 $\mathbf{v}_j$ 的当前坐标与最小二乘解之间的差距按因子 $1 - \eta\mu_j$ 收缩。在 $\eta = 0.05$ 下经过 1 轮（15 步）后，大特征值方向（$\mu_j = 3.2$）已缩减了 $1 - 0.84^{15} \approx 93\%$ 的差距，而小特征值方向（$\mu_j = 0.04$）仅缩减了 $1 - 0.998^{15} \approx 3\%$。两轮过后，梯度下降在充分确定方向上基本收敛，在噪声方向上却几乎未动，效果与岭估计量高度相似。这种相似性可以定量刻画：从接近零的权重出发，经过 $t$ 步后，沿 $\mathbf{v}_j$ 建立起的最小二乘坐标比例为 $1 - (1 - \eta\mu_j)^t$，与取 $\lambda \approx 1/(\eta t)$ 时的岭收缩因子 $\mu_j/(\mu_j + \lambda)$ 非常接近——当 $\mu_j \gg 1/(\eta t)$ 时两者都接近 $1$，当 $\mu_j \ll 1/(\eta t)$ 时两者都接近 $\eta t \mu_j$。我们在 $\eta = 0.05$ 下的最佳停止点在 30 到 45 步之间，对应的 $1/(\eta t)$ 介于 $0.45$ 与 $0.67$ 之间，与先验给出的 $\lambda = \frac{1}{3}$ 处于同一量级。然而若继续训练，那些难以确定的方向就会不断吸收标签噪声，把验证损失重新推高。因此，*早停*（early stopping）本身就是一种名副其实的正则化方法，且在本实验中与权重衰减精度相当。不过早停在部署上更棘手，因为最佳停止点会随学习率和小批量噪声变化，必须在每次训练全程持续监控验证数据（见练习 :exref:`ex_weight-decay-early-stopping`）。

<!--en:d52bb9d8-->
## 简洁实现

<!--en:ca6763fe-->
由于权重衰减在神经网络训练中无处不在，各大深度学习框架都允许直接由优化器执行更新 :eqref:`eq_wd-update`，无需修改损失函数。除了使用方便，这种集成在计算上也十分干净：优化器每步本就会遍历每个参数一次，顺带施加衰减因子几乎不增加任何开销。框架还支持按参数设置更新规则，使我们只对权重施加衰减而不动偏置。

<!--en:46a15796-->
我们只需继承 `d2l.LinearRegression` 定义 `WeightDecay`，并在 `configure_optimizers` 中将权重衰减超参数 `wd` 传给框架的 SGD 优化器（同时将偏置参数排除在衰减之外，使惩罚仅作用于权重 $\mathbf{w}$，与 :eqref:`eq_wd-objective` 保持一致）。

<!--en:90d19965-->
在 Gluon 中，实例化 `Trainer` 时直接以 `wd` 传入权重衰减超参数。由于 Gluon 会按每个参数各自的 `wd_mult` 属性缩放其衰减幅度，将偏置的 `wd_mult = 0` 即可免除偏置衰减。

<!--en:2d516e0f-->
PyTorch 优化器接受 `weight_decay` 参数。将参数拆分为两个参数组后，我们仅对 `net.weight` 施加 `weight_decay`，而让 `net.bias` 保持无正则化。与 :numref:`sec_linear_concise` 一样，我们在首次前向传播实例化延迟层的参数后调用 `weight_init`，从 $\mathcal{N}(0, 0.01^2)$ 初始化权重并将偏置初始化为零。

<!--en:024a5fac-->
Keras 优化器接受 `weight_decay` 参数，在每次更新前将每个变量乘以 $1 - \eta \cdot$ `weight_decay`。调用 `exclude_from_weight_decay` 即可免除偏置的收缩。

<!--en:a2ebde8c-->
虽然 `optax.sgd` 本身不直接包含权重衰减，但 Optax 通过串联梯度变换来组合优化器。这里 `add_decayed_weights` 将每个参数的 `wd` 倍加到其梯度上，而 `masked` 将该变换限制在满足谓词条件的参数上——即维数大于一的数组（权重矩阵，排除偏置向量）。

<!--en:e2aa15a0-->
为了与 `train_scratch(lambd, data)` 精确匹配，必须重新缩放两个超参数。由于内置平方误差损失省去了 $\frac{1}{2}$ 系数，我们像 :numref:`sec_linear_concise` 那样将学习率减半为 0.025。然而，衰减项 $\lambda\mathbf{w}$ 是在优化器内部注入的，并不随损失梯度放大。学习率减半后，优化器的权重衰减系数必须加倍至 $2\lambda = \frac{2}{3}$，这样每一步才能保持完全相同的收缩因子 $1 - 0.025 \cdot \frac{2}{3} = 1 - \frac{1}{60}$。

<!--en:f3701270-->
所得权重范数（约 1.2）复现了 $\lambda = \frac{1}{3}$ 时的从零实现结果；考虑到框架均方误差多出的 2 倍系数，验证损失（约为从零实现值的两倍）也完全吻合。注意，图中绘制的训练曲线现在跟踪的是普通均方误差而非带惩罚的损失，因为衰减项位于优化器而非损失函数内部。

<!--en:7ef42fab-->
在日常实践中，启用权重衰减只需传入这一个优化器超参数。在合成基准之外，我们很少事先知道噪声水平 $\sigma$ 或先验尺度 $\tau$，因此通常在多次候选运行中利用验证数据调节 $\lambda$。需要记住的是，上述基于范数的分析直接适用于线性模型，因为线性模型的权重就是函数本身的斜率。对于非线性函数，严格度量复杂度要微妙得多：再生核希尔伯特空间（RKHS）等框架将范数惩罚推广到了非线性函数，但经典核方法难以扩展到海量数据集。即便如此，对神经网络各层权重施加权重衰减，依然是现代深度学习中最可靠的正则化手段之一。

<!--en:30ac03ff-->
## 小结

<!--en:142c3a5e-->
在训练目标中加入 $\ell_2$ 平方惩罚项 $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$（同时不对偏置 $b$ 施加惩罚），可防止高维模型沿近乎共线的特征组合放大噪声。在小批量 SGD 中，该惩罚在每个梯度步之前将 $\mathbf{w}$ 乘以 $(1 - \eta\lambda)$——这正是*权重衰减*一词的由来——且等价于在各向同性高斯先验 $w_j \sim \mathcal{N}(0, \tau^2)$ 下、取 $\lambda = \sigma^2/(n\tau^2)$ 的最大后验估计。$\ell_1$ 惩罚的尖角会将权重推向精确的零，而光滑的 $\ell_2$ 惩罚在 $\frac{1}{n}\mathbf{X}^\top\mathbf{X}$ 的特征基下充当方向滤波器：将每个最小二乘分量乘以 $\mu_j/(\mu_j + \lambda)$，既保留数据充分确定的方向（$\mu_j \gg \lambda$），又强烈抑制噪声方向（$\mu_j \ll \lambda$），并将未观测到的零空间方向（$\mu_j = 0$）置零。

<!--en:2294243a-->
## 练习

<!--en:f004ea9f-->
1. **$\ell_1$ 更新**。将惩罚项 $\frac{\lambda}{2}\|\mathbf{w}\|^2$ 替换为 $\lambda \sum_j |w_j|$。
    1. 用练习 :exref:`ex_linear-regression-laplace-noise` 中的次梯度 $\operatorname{sign}(w_j)$ 代替 $|w_j|$ 的导数，推导 $\mathbf{w}$ 的小批量 SGD 更新规则。
    1. 分别在 $|w_j|$ 较大和较小时，比较单步更新中仅由惩罚项引起的 $w_j$ 变化量，与更新 :eqref:`eq_wd-update` 中惩罚项引起的变化量。
    1. （a）中的更新几乎永远不会把 $w_j$ 设为精确的零。将其拆分为先对 $L$ 走一步梯度步、再走一步惩罚步，并修改惩罚步，使其在会改变 $w_j$ 符号时直接将 $w_j$ 置零。将所得结果与 Lasso 的特征选择联系起来。这一修改后的步骤称为*软阈值化*（soft-thresholding），即 $\ell_1$ 范数的近端步（:numref:`subsec_mdl-proximal-operators`）。

<!--en:45bb8ce5-->
1. **收缩与惩罚**。权重衰减既可以在梯度步之前收缩权重，也可以在损失 $L$ 中加入 $\frac{\lambda}{2}\|\mathbf{w}\|^2$。
    1. 证明更新 $\mathbf{w} \leftarrow (1-\eta\lambda)\mathbf{w} - \eta\nabla L$ 与对带惩罚损失 $L + \frac{\lambda}{2}\|\mathbf{w}\|^2$ 做一步梯度下降完全等价。
    1. 假设在更新前，梯度按坐标乘以固定常数 $a_j > 0$ 缩放。先收缩再更新得到下方第一个式子，按带惩罚梯度更新得到第二个式子：

       $$w_j \leftarrow (1-\eta\lambda)\, w_j - \eta a_j \,\partial_{w_j} L
       \qquad \textrm{and} \qquad
       w_j \leftarrow w_j - \eta a_j \left(\partial_{w_j} L + \lambda w_j\right).$$

       确定两者在哪些 $a_j$ 下重合，并求出在 $\partial_{w_j} L = 0$ 的一步中第二个更新将 $w_j$ 收缩了多少倍。深度学习中的许多优化器都会如此缩放梯度。两种更新中，哪一种能让 $\lambda$ 对每个权重保持相同的衰减率？

    *改编自 Simon Prince，[Understanding Deep Learning](https://udlbook.github.io/udlbook/)，Problem 9.5。*
   :exlabel:`ex_weight-decay-shrinkage-vs-penalty`

<!--en:790c804a-->
1. [code] **作为增广最小二乘的岭回归**。将 300 个训练输入和标签中心化以消去偏置，并用两种方法计算 $\lambda = \frac{1}{3}$ 时的岭估计量。
    1. 直接求解线性方程组 :eqref:`eq_wd-ridge-normal`，例如使用 `np.linalg.solve`。
    1. 将 $\mathbf{X}$ 堆叠在 $\sqrt{n\lambda}\,\mathbf{I}$ 上方，并在标签 $\mathbf{y}$ 后连结 $d$ 个零，用 `lstsq` 求解普通最小二乘。

    验证两种方法的结果在舍入误差范围内一致，并解释原因。然后将所得结果的范数与 `train_scratch(lambd, data)` 返回的范数对比，指出两个过程之间可能造成差异的原因。

    *改编自 Hastie、Tibshirani 和 Friedman，[The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/)，Exercise 3.12。*
   :exlabel:`ex_weight-decay-augmented-least-squares`

<!--en:293e151d-->
1. [code] **扫描 $\lambda$**。对 $\lambda \in \{0.01, 0.1, 0.3, 1, 3, 10, 30\}$ 在 `data` 上训练 `WeightDecayScratch`。
    1. 在对数横轴上绘制最终验证损失和 $\mathbf{w}$ 的范数随 $\lambda$ 的变化，用水平线标出 `train_scratch(0, data)` 的对应值，并报告验证损失最小的 $\lambda$。
    1. 根据 :numref:`subsec_wd-shrinkage` 的特征值计算上述各值对应的 $\textrm{df}(\lambda)$，绘制验证损失随 $\textrm{df}(\lambda)$ 的变化曲线，并将形状与 :numref:`fig_capacity_vs_error` 对比。
    1. 先验给出的 $\lambda = \frac{1}{3}$ 是否接近扫描得到的最优值？分别生成噪声为 $\sigma = 0.5$ 和 $\sigma = 2$ 的数据，重新计算各自对应的先验 $\lambda$，并检验它是否随扫描最优值同步移动。

<!--en:3fb0d4b3-->
1. [code] **早停与权重衰减**。本节的无惩罚训练在两三轮后达到最低验证损失，大约与 $\lambda = \frac{1}{3}$ 训练结束时的验证损失相当。
    1. 从接近零的权重出发，在无惩罚损失上做梯度下降每步都将沿 $\mathbf{v}_j$ 的坐标与最小二乘值之差乘以 $1 - \eta\mu_j$，因此 $t$ 步后建立起该坐标的比例为 $1 - (1 - \eta\mu_j)^t$。针对 :numref:`subsec_wd-shrinkage` 中的特征值，在 $\eta = 0.05$、每轮 15 步下，分别取 $t$ 对应一轮、两轮和五十轮，绘制该因子随 $\mu_j$ 的变化曲线，并与 $\lambda = \frac{1}{3}$ 时的岭收缩因子 $\mu_j/(\mu_j + \lambda)$ 同图对比。哪个 $t$ 与岭回归最接近？
    1. 令 $\lambda = 0$，将 `WeightDecayScratch` 训练两轮，并按 :numref:`subsec_wd-shrinkage` 的方式沿特征向量分解其误差。将 $k$ 个难以确定方向和其余方向上的平方误差，与该节打印的 50 轮 $\lambda = 0$ 和 $\lambda = \frac{1}{3}$ 结果对比。
    1. 分别在 $\eta = 0.01$ 和 $\eta = 0.1$ 下重复无惩罚训练，并从 `trainer.history` 读取最佳轮次。解释最佳轮次如何变化，并说明早停在实践中需要哪些惩罚项所不需要的条件。
   :exlabel:`ex_weight-decay-early-stopping`

<!--en:0f14076e-->
1. [code] **权重多于样本**。● 生成包含 200 个特征但仅有 20 个训练样本的数据，真实权重为 $0.01$，偏置为 $0.05$，噪声 $\sigma = 0.01$，小批量大小为 5。
    1. 计算这 20 个训练输入对应的 $\frac{1}{n}\mathbf{X}^\top\mathbf{X}$ 的特征值。有多少个为零？为什么梯度下降永远不会改变沿这些特征向量方向的权重？
    1. 以 0.01 的学习率分别用 $\lambda = 0$ 和 $\lambda = 3$ 训练 30 轮，一次从 `WeightDecayScratch` 的随机初始化出发，一次从 $\mathbf{w} = \mathbf{0}$（传入 `sigma=0`）出发。运行前，先根据未确定方向上初始权重的范数预测这四个验证损失，然后再运行对比。
    1. 将全部四个损失与处处预测 $b^*$ 的模型对比。权重衰减在这里实现了什么？又有什么是无论取何值 $\lambda$ 都无法实现的？
   :exlabel:`ex_weight-decay-more-weights`

<!--en:844ede37-->
[讨论](https://d2l.discourse.group/t/98)

<!--en:caa16659-->
[讨论](https://d2l.discourse.group/t/99)

<!--en:564dca37-->
[讨论](https://d2l.discourse.group/t/236)

<!--en:6b4232f4-->
[讨论](https://d2l.discourse.group/t/17979)

<!--en:c0d49fbb-->
权重衰减与谱正则化<br>
**ℓ₂ 岭惩罚 · 乘法衰减 · ℓ₁ Lasso 稀疏性 · 高斯 MAP 先验 · 特征谱收缩**

<!--en:4119b181-->
::: {.slide title="共线特征为何让特征选择失效"}

<!--en:9cc4c16d-->
[动机：双温度计病态问题]{.kicker}

<!--en:35b2b139-->
- **模型 A**（$\mathbf{w} = (1, 1)^\top$）：平均两传感器 $x_1 \approx x_2$，$\|\mathbf{w}\|_2^2 = 2$，噪声方差减半。

<!--en:3f744e10-->
- **模型 B**（$\mathbf{w} = (501, -499)^\top$）：$\|\mathbf{w}\|_2^2 = 500{,}002$；拟合 $x_1 - x_2$ 的微小噪声，将 $2^\circ$ 漂移放大为 $+1{,}000$。

<!--en:a66da479-->
- **连续容量控制**：惩罚 $\|\mathbf{w}\|_2^2$ 保留全部 $d$ 个特征，同时连续抑制难以确定的方向。

<!--en:2cf057f6-->
::: {.slide title="ℓ₂ 惩罚目标函数（岭回归）"}

<!--en:f724b79a-->
[带惩罚的经验风险]{.kicker}

<!--en:a2293c59-->
- **利普希茨敏感度上界**：限制 $\|\mathbf{w}\|_2$ 即限制 $|\mathbf{w}^\top(\mathbf{x} - \mathbf{x}')| \leq \|\mathbf{w}\|_2\|\mathbf{x} - \mathbf{x}'\|_2$。

<!--en:95ba93f3-->
- **不惩罚偏置与特征标准化**：截距 $b$ 仅平移基线输出而不受惩罚；特征应标准化为单位方差。

<!--en:a5866a01-->
::: {.slide title="为何 ℓ₂ 正则化称为“权重衰减”"}

<!--en:e991f98c-->
[每步乘法收缩]{.kicker}

<!--en:6503debe-->
- **乘法收缩**：在执行数据梯度步 $-\eta\nabla_{\mathbf{w}} L_{\mathcal{B}}$ 前，每步先按 $(1 - \eta\lambda) < 1$ 将 $\mathbf{w}$ 向 $\mathbf{0}$ 收缩。

<!--en:8ea25100-->
- **无信号方向的几何衰减**：在 $\nabla_{\mathbf{w}} L_{\mathcal{B}} = \mathbf{0}$ 的方向上，权重按 $(1 - \eta\lambda)^t$ 指数衰减。

<!--en:49101ecf-->
::: {.slide title="约束几何：ℓ₂ 岭回归与 ℓ₁ Lasso 稀疏性"}

<!--en:d00aec2a-->
[为何 Lasso 置零坐标而岭回归保留全非零]{.kicker}

<!--en:fd70f1b9-->
由拉格朗日对偶性，最小化 $L(\mathbf{w}) + \frac{\lambda}{2}\|\mathbf{w}\|_p^p$ 等价于在范数球 $\|\mathbf{w}\|_p \leq r$ 内最小化 $L(\mathbf{w})$：

<!--en:e83f8235-->
- **$\ell_2$ 岭回归**（光滑圆盘 $\|\mathbf{w}\|_2 \leq r$）：以 $\hat{\mathbf{w}}$ 为中心的 $L(\mathbf{w})$ 椭圆等高线在远离坐标轴处与圆相切，保留全部非零坐标，偏好 $(1, 1)^\top$ 而非 $(2, 0)^\top$。

<!--en:2a112d62-->
- **$\ell_1$ Lasso**（尖角菱形 $\|\mathbf{w}\|_1 \leq r$）：$\ell_1$ 球 $\sum_j |w_j| \leq r$ 的尖角落在坐标轴上；等高线常先撞上尖角，令 $w_2 = 0$（**稀疏性** / 特征选择）。

<!--en:01998736-->
::: {.slide title="贝叶斯视角：高斯先验下的 MAP 估计"}

<!--en:93ba63e2-->
[λ 的概率推导]{.kicker}

<!--en:47ad64fc-->
- **零均值高斯先验 $w_j \sim \mathcal{N}(0, \tau^2)$**：最大化后验密度得到 $\lambda = \sigma^2 / (n\tau^2)$ 的岭回归（$\sigma = 1, n = 300, \tau = 0.1$ 时为 $1/3$）。

<!--en:e504a23b-->
::: {.slide title="高维测试平台：200 特征、300 样本"}

<!--en:e315e401-->
[从零实现的实验设置]{.kicker}

<!--en:c46e546c-->
- **参考基准**：最优参数 $(\mathbf{w}^*, b^*)$ 达到 $\frac{1}{2}\sigma^2 = 0.50$；常值预测器 $\mathbf{w} = \mathbf{0}$ 损失为 $\frac{1}{2}(\|\mathbf{w}^*\|_2^2 + \sigma^2) = 1.50$。

<!--en:d7956d5f-->
::: {.slide title="无正则化（λ = 0）与先验衰减（λ = 1/3）"}

<!--en:89652da5-->
[权重衰减治愈过拟合]{.kicker}

<!--en:74f6b6bb-->
对于 $\sigma = 1.0, n = 300, \tau = 0.1$，高斯先验公式给出 $\lambda = \sigma^2 / (n\tau^2) = 1 / (300 \times 0.01) = \frac{1}{3}$：

<!--en:75036030-->
- **无惩罚**（$\lambda = 0$）：训练损失降至 $\sim 0.25$（远低于 $0.50$ 噪声下界），验证损失升至 $1.1$–$1.9$，不优于 $1.50$ 的常值基线。

<!--en:0c756b35-->
- **加惩罚**（$\lambda = 1/3$）：验证损失稳定在约 $0.75$–$1.05$，$\|\hat{\mathbf{w}}\|_2 \approx 1.2$ 保持紧凑。

<!--en:993f4194-->
::: {.slide title="谱视角：XᵀX/n 特征基下的收缩"}

<!--en:680c30fc-->
[为何权重衰减是方向滤波而非盲目缩放]{.kicker}

<!--en:ec37b8fe-->
- **方差自适应滤波**：保留充分确定方向（$\mu_j \gg \lambda$），强抑制噪声共线方向（$\mu_j \ll \lambda$），置零零空间方向（$\mu_j = 0$）。

<!--en:665447b2-->
::: {.slide title="方向收缩因子 μ/(μ + λ) 可视化"}

<!--en:343e4f78-->
[方差自适应滤波]{.kicker}

<!--en:3c7644a3-->
- **半功率阈值**（$\mu_j = \lambda$）：经验特征方差等于 $\lambda$ 的特征方向，其最小二乘系数减半（$\frac{\mu_j}{\mu_j + \lambda} = \frac{1}{2}$）。

<!--en:e3497bb9-->
- **零空间归零**（$\mu_j = 0$）：任意未观测方向（$d > n$ 或完全重复特征）均置为 $0$。

<!--en:4ac8d736-->
- **双温度计解析**：对 $x_1 \approx x_2$，和方向 $\mathbf{v}_+ = (1, 1)^\top/\sqrt{2}$ 有 $\mu_+ \approx 2 \gg \lambda$（保留），差方向 $\mathbf{v}_- = (1, -1)^\top/\sqrt{2}$ 有 $\mu_- \approx 10^{-6} \ll \lambda$（归零，迫使 $\hat{w}_1 \approx \hat{w}_2 \approx 1$）。

<!--en:510ac963-->
::: {.slide title="200 维特征上的谱与误差分解"}

<!--en:f29b11c5-->
[误差分布在何处]{.kicker}

<!--en:6a2c0ce3-->
- **选择性去噪**：约 $k \approx 55$ 个特征值低于 $\lambda = 1/3$（$\operatorname{df} \approx 127$）；开启 $\lambda = 1/3$ 后，这些噪声方向上的平方误差降幅达 $2\times$–$6\times$。

<!--en:3f1b23b9-->
::: {.slide title="无正则化 SGD 为何过早见顶：早停"}

<!--en:136eff50-->
[梯度下降的谱动力学]{.kicker}

<!--en:726e8dea-->
- **依赖特征值的收敛速度**：沿 $\mathbf{v}_j$ 每步将到 $\hat{w}_{0,j}$ 的差距收缩 $(1 - \eta\mu_j)$——1 轮后（$\eta = 0.05$ 下 $15$ 步），$\mu_j = 3.2$ 已收敛 $93\%$，而 $\mu_j = 0.04$ 仅收敛 $3\%$。

<!--en:96c00333-->
- **作为谱滤波器的早停**：在 $T$ 步后停止等价于滤波器 $1 - (1 - \eta\mu_j)^T \approx \mu_j / (\mu_j + 1/(\eta T))$，无须惩罚项即近似岭回归。

<!--en:d03d2765-->
::: {.slide title="简洁实现：优化器层面的权重衰减"}

<!--en:e9edcc83-->
[框架参数组与掩码]{.kicker}

<!--en:2b37fcbb-->
- **免除偏置衰减**：优化器仅衰减权重，不对偏置施加惩罚。

<!--en:ca7208b3-->
::: {.slide title="框架 MSE 省去 1/2 时的超参数匹配"}

<!--en:40f83385-->
[简洁实现训练验证]{.kicker}

<!--en:a7b7a9a6-->
框架 MSE 省去了数据损失前的 $\frac{1}{2}$ 系数，数据梯度翻倍（$2\nabla L$），而优化器层面的权重衰减直接将 `wd` $\cdot\,\mathbf{w}$ 加入梯度而不经过损失函数：

<!--en:357f75db-->
- **`lr` 减半、`wd` 加倍**：为同时保持数据步 $-\eta \nabla L$ 与每步乘法衰减因子 $(1 - \eta\lambda) = 1 - 0.05 \times \frac{1}{3} = 1 - \frac{1}{60}$，设 `lr = 0.025`（$\eta/2$）和 `wd = 2 * lambd`（$2/3$）。

<!--en:cc7c8950-->
- **相同解**：简洁实现恢复相同的权重范数 $\|\hat{\mathbf{w}}\|_2 \approx 1.2$；其验证 MSE 为从零实现损失的两倍，正好对应省去的 $\frac{1}{2}$。

<!--en:7dbe50c1-->
::: {.slide title="概念自测：先验、收缩与自适应衰减"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:807bdf5d-->
解答以下三个问题：

<!--en:d05c6f63-->
1. **收缩真实权重的代价**：在 200 维特征基准上（$\|\mathbf{w}^*\|_2^2 = 2.0$，期望验证损失为 $\frac{1}{2}\|\mathbf{w} - \mathbf{w}^*\|_2^2 + 0.5$），$\mathbf{w} = 0.8\,\mathbf{w}^*$ 的验证损失是多少？

<!--en:6849d372-->
2. **$\lambda = \mu_j$ 处的有效参数量**：一个 $10$ 特征设计矩阵的特征值为 $\mu = 2.0$（$5\times$）、$0.5$（$3\times$）和 $0$（$2\times$）。$\lambda = 0.5$ 时 $\operatorname{df}(\lambda)$ 是多少？

<!--en:545920f3-->
3. **解耦权重衰减**（AdamW 对比 $\ell_2$ 惩罚）：若自适应优化器按 $a_j > 0$ 对各坐标梯度做预条件缩放，对比解耦更新 $w_j \leftarrow (1 - \eta\lambda)w_j - \eta a_j \partial_{w_j} L$ 与耦合更新 $w_j \leftarrow w_j - \eta a_j (\partial_{w_j} L + \lambda w_j)$。哪一种无论 $a_j$ 为何值都以相同速率衰减全部权重？

<!--en:557b98b6-->
**答案**：

<!--en:297edb21-->
1. 将 $\mathbf{w}^*$ 收缩 $20\%$ 得到 $\frac{1}{2}\|(0.8 - 1)\mathbf{w}^*\|_2^2 + 0.5 = \frac{1}{2}(0.04)(2.0) + 0.5 = 0.54$：仅比最优下界 $0.50$ 高 $0.04$，而无正则化拟合噪声的代价 $> 0.70$。

<!--en:9e6a6bf3-->
2. $10$ 个参数中有效参数量为 $\operatorname{df}(0.5) = 5 \cdot \frac{2.0}{2.0 + 0.5} + 3 \cdot \frac{0.5}{0.5 + 0.5} + 2 \cdot \frac{0}{0 + 0.5} = 5(0.8) + 3(0.5) + 0 = 5.5$。

<!--en:300dc7f0-->
3. **解耦更新**（`AdamW`）以统一因子 $(1 - \eta\lambda)$ 收缩每个权重；耦合更新将坐标 $j$ 收缩 $(1 - \eta a_j \lambda)$，导致历史梯度大的坐标（$a_j \ll 1$）衰减不足。

<!--en:ba43a2dd-->
::: {.slide title="小结与核心要点"}

<!--en:d018528e-->
[小结]{.kicker}

<!--en:5a8c4df5-->
| 权重衰减视角 | 数学表述 | 核心洞察 / 机制 |

<!--en:9a18c861-->
| **带惩罚优化** | $\min_{\mathbf{w}, b} L(\mathbf{w}, b) + \frac{\lambda}{2}\|\mathbf{w}\|_2^2$ | 限制利普希茨斜率 $\|\mathbf{w}\|_2$；不惩罚偏置 $b$；需标准化特征 |

<!--en:d74fc69a-->
| **SGD 乘法步** | $\mathbf{w} \leftarrow (1 - \eta\lambda)\mathbf{w} - \eta \nabla_{\mathbf{w}} L_{\mathcal{B}}$ | 每步在施加数据梯度前先将 $\mathbf{w}$ 按因子 $1 - \eta\lambda$ 向 $\mathbf{0}$ 收缩 |

<!--en:00b36fae-->
| **约束几何**（$\ell_2$ 对比 $\ell_1$） | 光滑球体 $\|\mathbf{w}\|_2 \leq r$ 对比菱形 $\|\mathbf{w}\|_1 \leq r$ | $\ell_2$ 岭回归在相关特征 $(1,1)$ 间分摊权重；$\ell_1$ Lasso 撞上坐标轴尖角（稀疏性） |

<!--en:68a148ea-->
| **贝叶斯 MAP 先验** | $w_j \sim \mathcal{N}(0, \tau^2),\, \epsilon \sim \mathcal{N}(0, \sigma^2) \Rightarrow \lambda = \frac{\sigma^2}{n\tau^2}$ | 最优惩罚与噪声信号比 $\sigma^2/\tau^2$ 成正比，并按 $1/n$ 衰减 |

<!--en:158b27bf-->
| **谱收缩** | $\mathbf{v}_j^\top\hat{\mathbf{w}}_\lambda = \frac{\mu_j}{\mu_j + \lambda}(\mathbf{v}_j^\top\hat{\mathbf{w}}_0)$, $\operatorname{df}(\lambda) = \sum_j \frac{\mu_j}{\mu_j+\lambda}$ | 保留充分确定方向（$\mu_j \gg \lambda$），压制病态噪声（$\mu_j \ll \lambda$） |
