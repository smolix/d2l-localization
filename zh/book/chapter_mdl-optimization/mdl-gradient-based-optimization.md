<!--en:df8214b0-->
# 梯度下降与曲率

<!--en:384ebabe-->
在实践中，学习率往往靠试错选定：先挑一个值，观察损失变化，如果训练发散就调小。由于每一步都沿损失梯度的反方向移动，梯度固定了方向，学习率只决定步距。然而，步距一旦选得不好，训练要么慢得令人煎熬，要么剧烈震荡发散。沿梯度方向的一步究竟能信任多远？这一上限又会迫使我们迭代多少步？

<!--en:3cda0bea-->
仅仅两个变量的函数就足以暴露其中的症结。考虑椭圆碗函数 $f(x, y) = \tfrac12(x^2 + 10\,y^2)$，它在 $y$ 方向上的弯曲程度是 $x$ 方向的十倍。从 $(2, 1)$ 出发，此处 $f = 7$，$\nabla f = (2, 10)$。沿负梯度方向迈出步长为 $\eta$ 的一步后，落点为 $(2 - 2\eta,\, 1 - 10\eta)$。取 $\eta = 0.01$ 时，损失几乎不动，仅降至 $6.01$；取 $\eta = 0.1$ 时，损失骤降至 $1.62$；取 $\eta = 0.25$ 时，损失反而*飙升*至 $12.4$。这三步全都指向下坡，变化的只有步长。

<!--en:ab4f8d17-->
罪魁祸首是曲率。短到足以在陡峭 $y$ 轴保持安全的步长，在平缓 $x$ 轴上却步履蹒跚。即便是最佳固定学习率，也需要 $69$ 次迭代才能将误差缩小 $10^6$ 倍（六位精度）。若把曲率比拉大到 $1000$——即贯穿本章的示例 $\tfrac12(x_1^2 + 1000\,x_2^2)$——梯度下降需要 $6{,}908$ 步，而加入动量可将步数压低到 $315$ 步。下面我们先在较平缓的碗函数上手工推演，其 Hessian 矩阵 $\mathrm{diag}(1, 10)$ 让每个数字都一目了然，同时给出更陡峭主线示例的对应步数。

<!--en:8bf0f06f-->
我们分三个阶段展开分析。首先，将光滑性形式化，把 :numref:`sec_mdl-multivariable_calculus` 中的局部线性近似升级为对有限步长的保证，导出下降引理 :eqref:`eq_mdl-opt-descent-lemma`。接着，在二次函数上精确求解梯度下降，看曲率之比如何化作条件数并锁定最优步长 :eqref:`eq_mdl-opt-optimal-step`。最后，引入动量并推导其 $\sqrt\kappa$ 收敛规律 :eqref:`eq_mdl-opt-hb-rate`。贯穿本节，这些方法只顺应曲率而不对曲率建模；直接建模曲率的方法（如牛顿法）留待 :numref:`sec_mdl-curvature-methods`。本节也假定梯度精确，小批量训练中的含噪梯度留到 :numref:`sec_mdl-stochastic-gradient-methods`。下文代码均使用纯 NumPy，方便将每条更新直接对照公式阅读。

<!--en:7ad2277a-->
## 下降方向与光滑性

<!--en:c6f64149-->
每一次梯度步都要回答两个问题：往哪走，以及走多远。第一个问题由一阶泰勒展开立即给出答案；第二个问题则需要掌握梯度本身能变化多快——正是这一假设，将局部线性近似转化为对有限步长的保证。

<!--en:2badfefb-->
### 最陡峭方向

<!--en:ffdb048f-->
在开篇示例中，我们直接沿 $-\nabla f$ 迈步，并未追问是否存在更好的方向。为了理解为什么负梯度是自然选择，对 $f : \mathbb{R}^d \to \mathbb{R}$ 做一阶展开。沿方向 $\mathbf{d}$ 迈出微小步长 $\eta > 0$ 时，函数值的变化为

<!--en:085324e4-->
在一阶近似下，这一变化量就是 $\eta$ 乘以方向导数 $\nabla f(\mathbf{x})^\top \mathbf{d}$。只要 $\nabla f(\mathbf{x})^\top \mathbf{d} < 0$，我们就称 $\mathbf{d}$ 为 $\mathbf{x}$ 处的**下降方向**。

<!--en:f16c6ba1-->
**命题（下降方向及其最陡者）**。*设 $f$ 在 $\mathbf{x}$ 处可微且 $\nabla f(\mathbf{x}) \neq \mathbf{0}$。*

<!--en:f51e7d57-->
1. *若 $\nabla f(\mathbf{x})^\top \mathbf{d} < 0$，则对所有充分小的 $\eta > 0$ 都有 $f(\mathbf{x} + \eta\,\mathbf{d}) < f(\mathbf{x})$。*

<!--en:915e23af-->
2. *在所有单位向量中，方向导数由归一化负梯度唯一最小化：*

<!--en:9fda6ef0-->
**证明**。对于第一条，定义 $\varphi(\eta) = f(\mathbf{x} + \eta\,\mathbf{d})$。由链式法则，$\varphi'(0) = \nabla f(\mathbf{x})^\top \mathbf{d} < 0$，因此对所有充分小的 $\eta > 0$，差商 $(\varphi(\eta) - \varphi(0))/\eta$ 严格为负，于是 $\varphi(\eta) < \varphi(0)$。对于第二条，Cauchy–Schwarz 不等式给出对任意单位向量 $\mathbf{d}$ 均有 $\nabla f(\mathbf{x})^\top \mathbf{d} \ge -\|\nabla f(\mathbf{x})\|\,\|\mathbf{d}\| = -\|\nabla f(\mathbf{x})\|$，等号成立当且仅当 $\mathbf{d}$ 是 $\nabla f(\mathbf{x})$ 的负标量倍。唯一满足条件的单位向量是 $-\nabla f(\mathbf{x})/\|\nabla f(\mathbf{x})\|$，它恰好达到该下界。$\blacksquare$

<!--en:11b66a64-->
在开篇的碗函数上，$(2, 1)$ 处的最陡单位方向是 $-(2, 10)/\sqrt{104} = (-0.196, -0.981)$，斜率为 $-\|\nabla f\| = -10.198$。坐标方向 $(-1, 0)$ 同样指向下坡，但斜率平缓得多，仅为 $-2$。事实上，所有与 $-\nabla f$ 成锐角的向量构成的整个开半空间都是下降方向；负梯度只是挑出了其中最陡的那一个。由于这一结论刻画的是斜率（步长趋于零时的极限），接下来我们在四个单位方向上检验，面对微小有限步长 $\eta = 0.01$ 时，这些斜率对实际下降量的预测有多准确。

<!--en:ca1de743-->
在 $\eta = 0.01$ 时，每个方向的实际变化量与 $\eta$ 乘以方向斜率的偏差都在百分之一以内，说明一阶模型对短步而言是可靠的向导。但可微性本身只承诺这么多：步长充分小时函数会下降。至于多小才算“充分小”，正是下面要回答的问题。

<!--en:9cc17f4a-->
### 光滑性与下降引理

<!--en:da9c59ce-->
**梯度下降**以固定**步长**（或学习率）$\eta > 0$ 重复执行最速下降步：

<!--en:7a5226f7-->
本节始终用 $k$ 标记迭代步数，并简记 $\mathbf{g}_k = \nabla f(\mathbf{x}_k)$。一阶泰勒展开论证了方向 $-\mathbf{g}_k$ 的合理性，但并未说明该方向能信任多远：一旦迭代点走得足够远、梯度发生显著变化，$\mathbf{g}_k$ 就不再代表 $f$ 的局部性态。要为有限步长提供保证，我们必须限制梯度的变化速率。

<!--en:6293e642-->
**定义（$L$-光滑性）**。若可微函数 $f$ 的梯度每移动单位距离的变化量不超过 $L$，则称其是 **$L$-光滑**的：

<!--en:c415e265-->
当 $f$ 二阶连续可微时，$L$-光滑性等价于其 Hessian 矩阵的所有特征值都落在 $[-L, L]$ 内。沿 $\mathbf{y}$ 到 $\mathbf{x}$ 的线段对 Hessian 积分即可由有界特征值推出 :eqref:`eq_mdl-opt-smoothness`，反之取差商极限即可得证（练习 :exref:`ex_mdl-gradient-based-optimization-smoothness-constants`a）。简言之，$L$ 封顶了所有方向上的曲率。开篇的碗函数具有常 Hessian 矩阵 $\mathrm{diag}(1, 10)$，因此 $L = 10$。相反，曲率无界增长的函数不存在全局光滑常数：$\tfrac14 x^4$ 的二阶导数为 $f''(x) = 3x^2$，没有有限的全局 $L$。稍后我们将用回溯线搜索来处理这种情况。

<!--en:71281cbf-->
光滑性将局部切平面升级为全局上界——一个二次天花板：

<!--en:3edee3cc-->
从几何上看，$f$ 的图像高出其在 $\mathbf{x}$ 处切平面的幅度，绝不会超过距离平方的 $\tfrac{L}{2}$ 倍。在证明这一不等式之前，先代入梯度步 $\mathbf{y} = \mathbf{x} - \eta\,\mathbf{g}$，观察两项的博弈：线性一阶下降量 $\eta\,\|\mathbf{g}\|^2$ 与 $\eta$ 成正比，而二次曲率惩罚 $\tfrac{L}{2}\eta^2\|\mathbf{g}\|^2$ 随 $\eta^2$ 增长。当 $\eta$ 较小时，线性下降占优；到了 $\eta = 2/L$，两项恰好抵消。

<!--en:018bd01e-->
**命题（下降引理）**。*若 $f$ 是 $L$-光滑的，则梯度步 :eqref:`eq_mdl-opt-gd-step` 满足*

<!--en:0e55d43e-->
*特别地，只要 $0 < \eta < 2/L$ 且 $\mathbf{g}_k \neq \mathbf{0}$，$f$ 严格下降。保证下降量在 $\eta = 1/L$ 处取得最大，此时 $f(\mathbf{x}_{k+1}) \le f(\mathbf{x}_k) - \tfrac{1}{2L}\|\mathbf{g}_k\|^2$。*

<!--en:ef0294e1-->
**证明**。先证二次上界 :eqref:`eq_mdl-opt-quadratic-ceiling`。令 $\psi(t) = f(\mathbf{x} + t(\mathbf{y} - \mathbf{x}))$（$t \in [0, 1]$）将 $f$ 限制在 $\mathbf{x}$ 与 $\mathbf{y}$ 之间的线段上，于是 $\psi'(t) = \nabla f(\mathbf{x} + t(\mathbf{y}-\mathbf{x}))^\top (\mathbf{y} - \mathbf{x})$。结合微积分基本定理、Cauchy–Schwarz 不等式与 Lipschitz 条件 :eqref:`eq_mdl-opt-smoothness`，得

<!--en:6ce317e1-->
代入梯度步 $\mathbf{y} = \mathbf{x}_k - \eta\,\mathbf{g}_k$，得

<!--en:97b8ac03-->
因子 $\eta(1 - L\eta/2)$ 严格为正当且仅当 $0 < \eta < 2/L$，并在 $\eta = 1/L$ 处取最大值。$\blacksquare$

<!--en:21f0cd1a-->
注意，上述证明只比较了 $\mathbf{x}_k$ 与连向 $\mathbf{x}_{k+1}$ 的线段上各点的梯度，因此只需 $\nabla f$ 在该线段上满足 $L$-Lipschitz 条件即可。我们在开篇的碗函数上检验这条引理，其中 $\|\mathbf{g}\|^2 = 104$，$L = 10$。取 $\eta = 1/L = 0.1$ 时，上界保证 $f \le 7 - 104/20 = 1.8$；取 $\eta = 0.01$ 时，上界保证 $f \le 7 - 104 \cdot 0.01 \cdot 0.95 = 6.012$；而取 $\eta = 0.25 > 2/L$ 时，因子 $1 - L\eta/2$ 变为负值，上界高过起点值，不再提供任何下降保证。这些上界与三步实际到达的函数值相比有多紧？

<!--en:509e9a9b-->
对两个稳定步长而言，上界紧得惊人：$6.0102$ 紧贴在 $6.012$ 下方，$1.62$ 也稳稳落在 $1.8$ 之下。而在 $\eta = 0.25$ 处，上界 $13.5$ 远高于起点值 $f = 7$，这一步也确实冲过头落到了 $12.375$。:numref:`fig_mdl-opt-descent-lemma-slice` 将两条曲线画成 $\eta$ 的函数。沿搜索方向，$\mathbf{g}^\top\mathrm{diag}(1, 10)\,\mathbf{g} = 1004$，因此真实目标函数是抛物线 $7 - 104\,\eta + 502\,\eta^2$，而二次上界是 $7 - 104\,\eta + 520\,\eta^2$。两条抛物线之所以贴得如此紧密，是因为此处的梯度几乎完全指向陡峭轴，方向曲率已非常接近 $L$。

<!--en:9a138444-->
![开篇示例上的下降引理。从 $(2,1)$ 沿 $-\mathbf{g}$ 方向看，真实目标函数是下方抛物线，二次上界 $f-\eta\|\mathbf{g}\|^2+\tfrac{L}{2}\eta^2\|\mathbf{g}\|^2$ 是上方抛物线，两者在 $\eta=0$ 处相切。在 $\eta=1/L=0.1$ 处最小化上界可保证 $f\le 1.8$，实际达到 $1.62$。超过 $2/L=0.2$ 后，上界高出起始值而不再有任何保证；在 $\eta=0.25$ 处目标值升至 $12.4$。](../img/mdl-opt-descent-lemma-slice.svg)

<!--en:34f134c7-->
简而言之，步长 $\eta = 1/L$ 最小化了二次上界，而 $f$ 必然落在该上界之下。:numref:`sec_mdl-single_variable_calculus` 在单变量情形下给出了同样的几何论证。

<!--en:c7df1c87-->
### 无凸性假设下的驻点保证

<!--en:190a3f20-->
令人意外的是，单靠下降引理——无需任何凸性假设——就足以对长时间运行施加定量约束：梯度不可能永远保持很大。

<!--en:340e8d12-->
**命题（梯度下降能找到近似驻点）**。*设 $f$ 是 $L$-光滑的且存在下界 $f_{\mathrm{low}}$，以 $\eta = 1/L$ 运行 :eqref:`eq_mdl-opt-gd-step`。则对任意 $K \ge 1$，有*

<!--en:03e6b2b2-->
**证明**。当 $\eta = 1/L$ 时，下降引理可改写为 $\|\mathbf{g}_k\|^2 \le 2L\,(f(\mathbf{x}_k) - f(\mathbf{x}_{k+1}))$。对 $k = 0, \ldots, K-1$ 求和，右端裂项相消得到 $2L\,(f(\mathbf{x}_0) - f(\mathbf{x}_K)) \le 2L\,(f(\mathbf{x}_0) - f_{\mathrm{low}})$。由于 $K$ 个数的最小值不超过它们的平均值，两边除以 $K$ 即得证。$\blacksquare$

<!--en:15085452-->
因此，仅凭 $f$ 有下界和光滑常数，前 $K$ 个迭代点中就至少有一个满足梯度范数平方为 $O(1/K)$。不过要记住，这一结论假定了全局常数 $L$；ReLU 网络并非光滑函数，因此对它们而言，这个界更多是理想化模型而非严格保证。

<!--en:80db5be2-->
然而，梯度很小并不保证 $f$ 到达最小值。考虑 $f(x, y) = \tfrac12 x^2 + \cos y$，它的下界为 $-1$ 且全局 $1$-光滑（其 Hessian 矩阵 $\mathrm{diag}(1, -\cos y)$ 的特征值落在 $[-1, 1]$ 内）。以 $\eta = 1$ 从 $(1, 0)$ 启动梯度下降，一步就把 $x$ 推到 $0$，而 $y$ 始终不变，因为 $\partial f/\partial y = -\sin y$ 在 $y = 0$ 处为零。算法停在 $(0, 0)$，此时 $f = 1$——这是一个沿 $x$ 向上弯曲、沿 $y$ 向下弯曲的鞍点，远高于 $(0, \pi)$ 处的真正最小值 $-1$。定理依然成立，因为鞍点处梯度确实为零，但它无法分辨我们停在了哪一类驻点。这种停滞其实是起点巧合所致：只要改从 $(1, y_0)$（任意微小 $y_0 \neq 0$）出发，每一步 $y \leftarrow y + \eta \sin y$ 都会把 $y$ 推离 $0$，直至落入最小值。一般而言，会使梯度下降收敛到含负曲率方向鞍点的起始点只构成零测度集（:numref:`subsec_opt-intro-saddles`），因此随机初始化能够避开它们，尽管迭代点可能会在鞍点附近徘徊很久。对凸目标而言，这个问题根本不存在：每个驻点都自动是全局最小值（:numref:`sec_mdl-convexity`）。

<!--en:0e939d12-->
### 回溯线搜索

<!--en:4462ad16-->
使用 $\eta = 1/L$ 的前提是事先知道 $L$。实践中我们很少知道它，即便存在全局 $L$，损失曲面各处的局部曲率也相差悬殊，单一全局常数往往过于保守。**线搜索**在运行时动态调整步长。给定候选步长 $\eta$，只有当实际下降量至少达到一阶模型预测下降量的固定比例 $c \in (0, 1)$ 时才接受该步——这就是 **Armijo 条件**（又称充分下降条件）:cite:`Armijo.1966`：

<!--en:dc35ef3d-->
右端不过是将线性泰勒预测的斜率按比例 $c$ 缩减。**回溯**从乐观的试探步长 $\eta_0$ 出发，反复将 $\eta$ 折半，直到满足 :eqref:`eq_mdl-opt-armijo`。由下降引理，只要 $1 - L\eta/2 \ge c$，即 $\eta \le 2(1-c)/L$，该检验就必然通过。因此，循环总能在有限次折半后终止，并返回满足 $\eta \ge \min\big(\eta_0,\, (1-c)/L\big)$ 的步长——与理论阈值最多相差两倍——且完全无需预先知道 $L$。

<!--en:f8be104c-->
更妙的是，这一保证只需要迭代点实际经过的区域上有界曲率 $L$。考察没有全局 $L$ 的四次函数 $f(x) = \tfrac14 x^4$，从 $x_0 = 3$ 出发并取 $c = \tfrac12$。由于回溯从不让 $f$ 增大，所有迭代点都停留在 $[-3, 3]$ 内，其中 $f''(x) = 3x^2 \le 27$。任何满足 $\eta \le 1/27$ 的试探步都会把 $x$ 映到 $x(1 - \eta x^2)$，落在 $\tfrac23 x$ 与 $x$ 之间，从而整条线段都留在 $[-3, 3]$ 中，局部取 $L = 27$ 即足够。由于四次函数在远离原点处极陡、在原点附近又趋于平坦，没有任何单一固定步长能兼顾整条轨迹。下面我们从 $x_0 = 3$ 对比两种策略：固定步长 $\eta = 0.3$（在原点附近完全安全）以及从 $\eta_0 = 1$ 开始的回溯线搜索。

<!--en:b9516343-->
固定步长瞬间爆炸：仅仅六步之后，$|x_6| \approx 6.5 \times 10^{103}$。因为更新 $x \mapsto x(1 - \eta x^2)$ 缩小 $|x|$ 当且仅当 $\eta x^2 < 2$，从 $x_0 = 3$ 出发的固定步长在 $\eta < 2/9 \approx 0.22$ 时收敛，超过即发散。注意，这里的稳定性阈值是 $2/9$，而非 $2/f''(x_0) = 2/27$；$2/f''(x_0)$ 规则只属于二次函数。朝原点迈出的一步实际经历的是 $0$ 到 $x$ 之间 $f''$ 的平均值（即 $x^2$），而非其峰值 $3x^2$。下降引理必须防备线段上的最坏曲率，因此只认证了真实安全范围的三分之一。

<!--en:8bbb6eb0-->
相比之下，回溯在第一步接受了 $0.031$。它的前一次试探 $0.0625$ 未通过 Armijo 检验——在这个四次函数上，该检验成立当且仅当 $\eta x^2 \le 0.456$（在 $x_0 = 3$ 处大约要求 $\eta \le 0.05$）。随着迭代点移向原点、曲率逐渐平缓，被接受的步长自动放大（$0.0625, 0.125, 0.25, 0.5, 1.0$，均接近 $0.3/x^2$），因为线搜索实时探测了局部曲率。深度学习训练很少使用回溯，因为小批量损失噪声太大，难以可靠比较两个候选步长，而且每次试探都要额外付出一次前向传播的开销。取而代之的是预先用学习率调度指定步长（:numref:`sec_scheduler`）。

<!--en:c2afc66a-->
### 松弛光滑性与梯度裁剪

<!--en:74d2d8d9-->
学习率调度无法在迭代点闯入高曲率区域时即时响应。训练中用于应对这一点的防护措施是梯度裁剪，而四次函数恰好揭示了它为何有效。曲率 $f''(x) = 3x^2$ 虽然无界，但它只在梯度 $f'(x) = x^3$ 同样很大处才很大：对所有 $x$ 都有 $3x^2 \le 4 + |x|^3$。若一个二阶可微函数的曲率能以这种方式被梯度控制，则称其为 **$(L_0, L_1)$-光滑**的 :cite:`Zhang.He.Sra.ea.2020`：

<!--en:a264463f-->
其中左端的范数是 Hessian 矩阵绝对值最大的特征值。令 $L_1 = 0$ 就退回 $L$-光滑性，而四次函数满足 $L_0 = 4$、$L_1 = 1$。在这一条件下，下降引理所能认证的步长不再是常数 $1/L$，而是量级为 $1/(L_0 + L_1\|\mathbf{g}\|)$：在梯度小时是固定步长，在梯度大时则是量级为 $1/L_1$ 的固定*步距* $\eta\,\|\mathbf{g}\|$。梯度裁剪以阈值 $c$ 将 $\mathbf{g}$ 替换为 $\min(1, c/\|\mathbf{g}\|)\,\mathbf{g}$，零额外开销地走出了这种步子。在四次函数上取 $c = 1$ 时，刚才发散的步长 $\eta = 0.3$ 现在每步只将 $x$ 移动 $0.3$，直至 $|x| \le 1$，随后顺利收敛（练习 :exref:`ex_mdl-gradient-based-optimization-relaxed-smoothness`）。

<!--en:544a7560-->
## 二次模型与条件数

<!--en:59dcafc2-->
开篇我们承诺解释为什么一个碗需要 $69$ 步而另一个需要 $6{,}908$ 步。两个目标都是二次函数，而在二次函数上梯度下降有闭式解。令人惊叹的是，迭代次数归结为单一物理量：最大曲率与最小曲率之比。

<!--en:0ecb335e-->
### 病态狭谷

<!--en:17992a6e-->
在动笔推算之前，先看 :numref:`fig_mdl-opt-gd-bowl-vs-valley`，它对比了梯度下降在两个二次函数上的表现。在圆润的碗中，迭代点几乎笔直走向最小值；而在狭长的山谷里，谷壁陡峭而谷底平缓：任何接近谷壁所设稳定上限的步长都会冲过谷底在两壁之间反复弹跳，同时沿谷底几乎寸步难行，形成经典的锯齿轨迹。（图中狭谷使用 $\mathrm{diag}(1, 20)$ 与 $\eta = 0.097$，略低于稳定上限 $0.1$，产生了图注所列的收缩因子。）

<!--en:4d3bf1db-->
![梯度下降在两个二次函数 $f(\mathbf{x})=\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 上的表现。左：在良态碗中，迭代点几乎笔直奔向最小值。右：在病态狭谷中，接近稳定上限的步长使陡峭模态过冲并交替变号（因子 $-0.94$），而平缓轴每步仅收缩 $0.90$。](../img/mdl-opt-gd-bowl-vs-valley.svg)

<!--en:5aed6a80-->
二次函数值得彻底剖析，因为任何光滑函数在严格最小值附近都形如二次函数。在具有正定 Hessian 矩阵 $\mathbf{A}$ 的最小值 $\mathbf{x}^\star$ 附近，二阶泰勒展开将 $f$ 近似为 $f(\mathbf{x}^\star) + \tfrac12 (\mathbf{x}-\mathbf{x}^\star)^\top \mathbf{A}\, (\mathbf{x}-\mathbf{x}^\star)$。将最小值平移至原点并舍去加性常数，即得我们的模型问题：

<!--en:41e611fb-->
其梯度为 $\mathbf{A}\mathbf{x}$，Hessian 矩阵为 $\mathbf{A}$，因此光滑常数就是 $L = \lambda_{\max}$。最大曲率与最小曲率之比

<!--en:ac051a53-->
称为该问题的**条件数**。对开篇碗函数 $\mathrm{diag}(1, 10)$ 它是 $10$，对本章主线示例则是 $10^3$。由于 $\mathbf{A}$ 对称正定，$\kappa$ 与 :numref:`subsec_mdl-condition-number` 中引入的奇异值比 $\kappa(\mathbf{A})$ 完全一致。

<!--en:b2a1dc71-->
### 逐模态收缩与稳定上限

<!--en:2a04ace3-->
:numref:`fig_mdl-opt-gd-bowl-vs-valley` 中的锯齿震荡直接源于最陡方向施加的步长上限。为了精确定位这一上限并看清它把平缓方向拖慢到了何种程度，我们来精确求解二次函数上的梯度下降——一如既往，从单变量开始。

<!--en:d3250905-->
取 $f(u) = \tfrac{\lambda}{2} u^2$（$\lambda > 0$）。一步梯度下降将 $u_k$ 映到 $u_{k+1} = u_k - \eta\lambda u_k$，因此

<!--en:82e5f3fd-->
每次迭代只是把误差乘以同一个标量因子 $1 - \eta\lambda$。收敛当且仅当 $|1 - \eta\lambda| < 1$，即 $0 < \eta < 2/\lambda$。在理想点 $\eta = 1/\lambda$ 处，迭代点一步落到 $0$。当 $1/\lambda < \eta < 2/\lambda$ 时，该因子为负，$u_k$ 每步变号并向零收缩。例如对 $\lambda = 10$，$\eta = 0.1$ 给出因子 $0$，$\eta = 0.19$ 给出 $-0.9$，而 $\eta = 0.21$ 给出 $-1.1$，导致发散。

<!--en:99c3e351-->
$d$ 维二次函数保持完全相同的结构。因为 $\nabla f(\mathbf{x}) = \mathbf{A}\mathbf{x}$，更新 :eqref:`eq_mdl-opt-gd-step` 化为

<!--en:3b20366c-->
每步施加同一个线性算子，因此 $k$ 步之后 $\mathbf{x}_k = (\mathbf{I} - \eta\mathbf{A})^k\mathbf{x}_0$。由于 $\mathbf{A}$ 对称，它存在一组标准正交特征向量基（:numref:`sec_mdl-eigendecompositions`）。在此特征基中将 $\mathbf{x}_k$ 记为坐标 $u_i^{(k)}$。矩阵 $\mathbf{I} - \eta\mathbf{A}$ 共享相同的特征向量，对应特征值为 $1 - \eta\lambda_i$，于是各坐标完全解耦并独立演化：

<!--en:fde67aa1-->
可见，$d$ 维二次函数上的梯度下降不过是 $d$ 个独立的单变量递推——每个特征值（或称**模态**）对应一个。由因子 $1 - \eta\lambda_i$ 立即得出两个推论：

<!--en:e66e3b1a-->
* **收敛性**要求每个模态都满足 $|1 - \eta \lambda_i| < 1$，这归结为 $0 < \eta < 2/\lambda_{\max} = 2/L$。这一阈值称为**稳定上限**。在二次函数上，下降引理作为充分条件给出的 $2/L$ 同时也是严格必要的。一旦将 $\eta$ 推过此界，最陡模态的因子便跌破 $-1$：即便其余模态平稳衰减，该坐标仍会以不断放大的振幅震荡。

<!--en:83bb6276-->
* **收敛速度**由最慢模态决定。误差范数按 $\rho(\eta)^k$ 衰减，其中 $\rho(\eta) = \max_i |1 - \eta\lambda_i|$ 是 $\mathbf{I} - \eta\mathbf{A}$ 的**谱半径**——即绝对值最大的特征值。

<!--en:368941cf-->
在 $\mathbf{A} = \mathrm{diag}(1, 10)$ 上，稳定上限为 $\eta = 0.2$。运行下面的扫描实验前，不妨先预测从 $(1, 1)$ 出发经过 $60$ 步后，哪个步长留下的误差最小：谨慎的 $0.02$、下降引理偏爱的 $0.1 = 1/L$，还是更靠近上限的值？

<!--en:253a9101-->
谨慎的 $\eta = 0.02$ 虽然安全却很迟缓（$\rho = 0.98$，$60$ 步后误差仍有 $0.3$）。在 $\eta = 0.1$ 时，陡峭模态一步归零，但慢模态仍把整体速率锁在 $\rho = 0.9$。有趣的是，$\eta = 0.19$ 的速率恰好也是 $\rho = 0.9$，原因截然相反：此时是陡峭模态以因子 $-0.9$ 震荡。介于两者之间的 $\eta = 2/11 \approx 0.182$ 平衡了两个极端，将误差压低了两个数量级（$\rho = 0.818$，误差 $8.3 \times 10^{-6}$）。恰好踩在上限 $\eta = 0.2$ 上时，陡峭模态因子为 $-1$，在 $\pm 1$ 之间永不衰减地来回翻转，因此 $\|\mathbf{x}_{60}\| = 1.0$。稍稍越界到 $\eta = 0.21$，六十步便将误差吹胀到 $3 \times 10^{2}$。

<!--en:6d5bee82-->
### 最优步长

<!--en:4ae17cd2-->
在稳定区间内，哪个固定步长 $\eta$ 收敛最快？上面的扫描已经直接指向答案：让两个极端模态达成平衡。对任意固定 $\eta$，映射 $\lambda \mapsto |1 - \eta\lambda|$ 描出一条顶点在 $\lambda = 1/\eta$ 的 V 形折线。在区间 $[\lambda_{\min}, \lambda_{\max}]$ 上，V 形函数必在某个端点取最大值，因此 $\rho(\eta) = \max\big(|1 - \eta\lambda_{\min}|,\, |1 - \eta\lambda_{\max}|\big)$。一旦 $\eta$ 超过 $1/\lambda_{\max}$，继续增大步长只会帮到 $\lambda_{\min}$ 处的慢模态，同时损害 $\lambda_{\max}$ 处的陡模态。

<!--en:4f4ad9d4-->
**命题（二次函数上的最优固定步长）**。*对 $f(\mathbf{x}) = \tfrac12 \mathbf{x}^\top \mathbf{A} \mathbf{x}$，使收敛因子 $\rho(\eta) = \max_i |1 - \eta\lambda_i|$ 最小化的步长为*

<!--en:865c33dc-->
**证明**。对任意 $\eta$，都有 $\rho(\eta) \ge \max(1 - \eta\lambda_{\min},\, \eta\lambda_{\max} - 1)$，而两个数的最大值不小于它们的任意凸组合。选取权重 $\lambda_{\max}/(\lambda_{\min}+\lambda_{\max})$ 与 $\lambda_{\min}/(\lambda_{\min}+\lambda_{\max})$，即可干净地消去含 $\eta$ 的项：

<!--en:2b9d00d6-->
等号成立当且仅当两项相等，即 $1 - \eta\lambda_{\min} = \eta\lambda_{\max} - 1$，解得 $\eta = \eta^\star$。在 $\eta^\star$ 处，两个端点均等于 $(\kappa - 1)/(\kappa + 1)$，且 V 形曲线让每个内部特征值都低于这一高度，因此该下界得以达到。$\blacksquare$

<!--en:03a7eea2-->
:numref:`fig_mdl-opt-eta-tent` 在 $\mathrm{diag}(1, 10)$ 上直观展示了这一证明：最优的 V 形折线恰好让两个端点处于同一高度。这里 $\eta^\star = 2/11$，$\rho = 9/11 = 0.818$，因此获得六位精度需要 $\log 10^6/\log(11/9) \approx 69$ 步。在本章主线示例（$\kappa = 1000$）上，$\rho = 999/1001$，同样的六位精度需要 $6{,}908$ 步。

<!--en:6c436804-->
![逐模态收缩因子 $|1-\eta\lambda|$ 形成顶点在 $\lambda = 1/\eta$ 的 V 形，收敛因子 $\rho(\eta)$ 取两个极端特征值 $\lambda_{\min} = 1$ 与 $\lambda_{\max} = 10$ 处较大者。选 $\eta = 0.1$ 立即消除陡模态，但慢模态仍以 $0.9$ 收缩；最优步长 $\eta^\star = 2/(\lambda_{\min} + \lambda_{\max})$ 使两端点齐平于 $(\kappa-1)/(\kappa+1) = 9/11$。压低任一端点都会抬高另一端。](../img/mdl-opt-eta-tent.svg)

<!--en:65536caa-->
当 $\kappa = 1$（完美圆碗）时，$\rho = 0$，一步即达最小值。当 $\kappa$ 很大时，$(\kappa-1)/(\kappa+1) \approx 1 - 2/\kappa$，于是 $\log(1/\rho) \approx 2/\kappa$，将误差缩小 $\epsilon$ 倍大约需要 $\tfrac{\kappa}{2}\log\tfrac1\epsilon$ 次迭代：**梯度下降的迭代次数随条件数线性增长**。瓶颈一句话就能说清：稳定性迫使步长服从最陡模态 $\eta \lesssim 2/\lambda_{\max}$，使得最平缓模态每步只能推进 $\eta\,\lambda_{\min} \approx 2/\kappa$。

<!--en:31255647-->
在 $\eta^\star$ 处，因子 $\rho$ 的约束力甚至强于渐近速率。在 $\mathrm{diag}(1, 10)$ 上，两个逐模态因子分别是 $+9/11$ 与 $-9/11$（即扫描表中的 $\eta = 2/11$ 行）：慢模态单调收缩，陡模态交替变号。因为两个坐标按相同幅度收缩，$\|\mathbf{x}_k\|$ 在每一步都精确收缩 $(\kappa-1)/(\kappa+1)$，而非仅仅在平均意义上如此。

<!--en:44b82a2f-->
### 稳定性边缘

<!--en:2d254bb2-->
稳定上限似乎为神经网络给出了一个简单的配方：计算**锐度**（最大 Hessian 特征值 $\lambda_{\max}(\nabla^2 f)$），然后令 $\eta < 2/\lambda_{\max}$。但在实际训练神经网络时，情况并非如此，因为 Hessian 矩阵会沿轨迹演化。在全批量梯度下降下，锐度通常会不断攀升，直至触及大约 $2/\eta$ 并在该阈值附近徘徊；与此同时，尽管损失在许多单步中向上跳升，从长期来看却持续下降 :cite:`Cohen.Kaur.Li.ea.2021`。:numref:`subsec_gd-edge-of-stability` 在一个小型 $\tanh$ 网络上运行了该实验并做了详细考察。此处我们只问一个更聚焦的问题：二次模型能解释这种现象的多少？

<!--en:6f4c89ba-->
大约一半。在 Hessian 矩阵的特征基中，最大模态的乘子是 $1 - \eta\lambda_{\max}$，它恰好在 $\lambda_{\max} > 2/\eta$ 时跌破 $-1$。该坐标随后交替变号且振幅增大，这解释了为什么总体呈下降趋势的损失会在单步中突然飙升。然而，在固定的二次函数上，这种增长会发散到无穷大。真正将锐度拉回来的机制位于二次近似之外：二次模型忽略的三阶泰勒项，把这种震荡转化成了朝向锐度更低的平坦区域的缓慢漂移 :cite:`Damian.Nichani.Lee.2023`。练习 :exref:`ex_mdl-gradient-based-optimization-edge-of-stability-momentum` 表明，加入动量会将这一稳定性阈值移至 $(2 + 2\beta)/\eta$。

<!--en:8dcf4f5e-->
### 从二次函数到凸函数

<!--en:1e769f29-->
超越二次函数后依然成立的核心结论，是迭代次数对 $\kappa$ 的线性依赖。若可微函数始终位于其每条切平面之上或与之重合，则称其为凸函数；若它高出切平面至少一个二次余量，即对所有 $\mathbf{x}, \mathbf{y}$ 有 $f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \tfrac{\mu}{2}\|\mathbf{y} - \mathbf{x}\|^2$，则称其为 $\mu$-强凸函数；:numref:`sec_mdl-convexity` 将系统展开这两个概念。若 $f$ 既是 $L$-光滑又是 $\mu$-强凸的，则在每一点它都被夹在曲率为 $\mu$ 和 $L$ 的两个二次函数之间。比值 $\kappa = L/\mu$ 取代了 $\lambda_{\max}/\lambda_{\min}$，以 $\eta = 1/L$ 运行的梯度下降满足

<!--en:733f0037-->
这同样需要 $O(\kappa\log\tfrac1\epsilon)$ 次迭代。如果 $f$ 光滑且凸但非强凸，梯度下降仍收敛到全局最优，只是退化为较慢的次线性速率 $O(1/k)$；若彻底放弃凸性，就只剩下驻点界 :eqref:`eq_mdl-opt-stationarity-rate`。相关证明依赖凸性，将在 :numref:`subsec_mdl-convergence-rates` 中展开，并把这些一般上界与二次函数上更紧的速率进行对照。

<!--en:49d722bd-->
## 动量与加速

<!--en:a30d1252-->
梯度下降需要 $O(\kappa)$ 次迭代，是因为单一的步长必须同时迁就最陡和最平缓的模态。动量保持每步仅计算一次梯度的开销，却通过改写更新规则让所有模态以相同速率收缩。

<!--en:3d92a1fc-->
### 重球动量

<!--en:5b5bdcfc-->
狭谷的几何形状直接指明了改进方向。沿陡峭谷壁，相邻两步的梯度方向相反（即 :numref:`fig_mdl-opt-gd-bowl-vs-valley` 中的锯齿震荡），对近期梯度求平均就能抵消震荡；沿平缓谷底，相邻梯度虽小却方向一致，将它们累加就能积蓄速度。一个简单的机制可以一举两得：赋予迭代点带记忆的速度。**重球动量** :cite:`Polyak.1964` 将普通梯度步替换为

<!--en:c166b355-->
其中 $\beta \in [0, 1)$ 是动量参数。速度 $\mathbf{v}_k$ 是历史梯度的指数衰减和。因为 $\mathbf{v}_k = \mathbf{x}_k - \mathbf{x}_{k-1}$，消去 $\mathbf{v}$ 即可得到等价的两步形式

<!--en:a6ffccb9-->
每次更新先走一步梯度，再加上上一步位移的 $\beta$ 倍；令 $\beta = 0$ 即退回普通梯度下降。

<!--en:72aeae36-->
在二次函数上，各模态依然完全解耦。在梯度为 $\lambda u_k$ 的单个模态中，两步更新写作 $u_{k+1} = (1 + \beta - \eta\lambda)\, u_k - \beta\, u_{k-1}$，每一步迭代都依赖前两步。这种二阶递推正是阻尼谐振子——在摩擦系数为 $1 - \beta$ 的碗中滚动的重球——的离散对应物，其中 $\beta$ 控制阻尼大小。

<!--en:3e27f3a6-->
:numref:`fig_mdl-opt-momentum-damping` 展示了 $\mathrm{diag}(1, 10)$ 上由此产生的三种状态，三组实验都采用梯度下降的最优步长 $\eta = 2/11$。动量过小时，轨迹像普通梯度下降一样锯齿震荡；动量恰到好处时，仅一次过冲便平滑落定；动量过大时，重球惯性过剩，绕着最小值盘旋。下面我们将为这三种状态给出精确收敛速率——并发现要达到最快收敛，还需要更大的步长。

<!--en:551c4325-->
![$\kappa=10$ 狭谷 $\tfrac12(x^2+10y^2)$ 上的重球动量，三条轨迹均采用梯度下降步长 $\eta=2/11$。动量过小时呈锯齿震荡（陡模态系数 $1+\beta-\eta\lambda_{\max}$ 为负，产生负实根）；该步长下的临界阻尼 $\beta$ 收敛最快；动量过大则绕最小值盘旋。要达到最优的 $\sqrt\kappa$ 速率 $0.52$，需改用 :eqref:`eq_mdl-opt-hb-tuning` 中更大的步长 $\eta_{\mathrm{HB}}$，而在该步长下 $\beta=0.05$ 会发散。](../img/mdl-opt-momentum-damping.svg)

<!--en:05b2d0a1-->
### $\sqrt{\kappa}$ 规律

<!--en:dbe43576-->
下面我们证明，只要选对参数对 $(\eta, \beta)$，每个模态都能以完全相同的速率 $(\sqrt\kappa - 1)/(\sqrt\kappa + 1)$ 收缩。对 $\kappa = 10$，最优参数对为 $\beta^\star \approx 0.27$、$\eta_{\mathrm{HB}} \approx 0.23$，将收缩因子从梯度下降的 $0.82$ 压低到 $0.52$——只需 $27$ 步而非 $69$ 步即可达到六位精度。令人惊叹的是，整个结论仅源于单个模态的一条代数事实。

<!--en:9f2c41b3-->
**命题（重球动量以 $\sqrt\beta$ 收缩所有模态）**。*设 $0 < \beta < 1$。在 $f(u) = \tfrac{\lambda}{2}u^2$ 上，重球迭代满足 $u_{k+1} = (1 + \beta - \eta\lambda)u_k - \beta u_{k-1}$。只要 $(1 - \sqrt\beta)^2 \le \eta\lambda \le (1 + \sqrt\beta)^2$，特征多项式的两个根模长均为 $\sqrt\beta$，且对 $k \ge 1$ 有 $|u_k| \le C\,k\,\beta^{k/2}$，其中常数 $C$ 取决于 $u_0$、$u_1$ 和 $\eta\lambda$。仅在出现重根的两个端点处才需要线性因子 $k$。*

<!--en:85b2d681-->
**证明**。将试探解 $u_k = z^k$ 代入递推式并除以 $z^{k-1}$，得到特征方程

<!--en:07bb9106-->
两根之积为 $\beta$。当判别式 $(1 + \beta - \eta\lambda)^2 - 4\beta$ 为负，即 $|1 + \beta - \eta\lambda| < 2\sqrt\beta$（整理为 $(1 - \sqrt\beta)^2 < \eta\lambda < (1 + \sqrt\beta)^2$）时，两根构成共轭复数对。由于共轭复数 $z, \bar z$ 满足 $|z|^2 = z\bar z = \beta$，无论 $\lambda$ 为何值，两根模长均为 $\sqrt\beta$，通解 $u_k = a z^k + b \bar z^k$ 满足 $|u_k| \le (|a| + |b|)\beta^{k/2}$。在两个端点处判别式为零，得到二重实根 $(1 + \beta - \eta\lambda)/2 = \pm\sqrt\beta$。重根 $z$ 对应的通解为 $u_k = (a + bk)z^k$，这正是额外因子 $k$ 的来源。$\blacksquare$

<!--en:035c2353-->
**推论（最优调参）**。将两个极端模态恰好置于复根区间的两端：$\eta\lambda_{\min} = (1 - \sqrt\beta)^2$ 与 $\eta\lambda_{\max} = (1 + \sqrt\beta)^2$。于是所有中间特征值都落入区间内部，每个模态的根模长均为 $\sqrt\beta$。两边开方得 $\sqrt{\eta\lambda_{\max}} - \sqrt{\eta\lambda_{\min}} = 2\sqrt\beta$ 与 $\sqrt{\eta\lambda_{\max}} + \sqrt{\eta\lambda_{\min}} = 2$。由第二式解出 $\eta$，并将第一式除以第二式，即得 $\sqrt\beta = (\sqrt\kappa - 1)/(\sqrt\kappa + 1)$。采用如下调参

<!--en:0d2ce7d5-->
重球动量使每个模态均按如下速率收缩

<!--en:a3abe1f7-->
将其与 :eqref:`eq_mdl-opt-optimal-step` 对比：动量把 $\kappa$ 换成了 $\sqrt\kappa$，将迭代复杂度从 $O(\kappa \log \tfrac1\epsilon)$ 猛砍至 $O(\sqrt{\kappa} \log \tfrac1\epsilon)$ :cite:`Polyak.1964`。在有限步数 $k$ 下，两端极端模态的重根会带来一点温和的对数开销：误差按 $k\rho^k$ 缩放，由 $\log(1/\rho) \approx 2/\sqrt\kappa$ 可知，达到精度 $\epsilon$ 需解 $k \approx \tfrac{\sqrt\kappa}{2}\big(\log\tfrac1\epsilon + \log k\big)$——即渐近规律外加一个 $\sqrt\kappa\log\kappa$ 量级的修正项。

<!--en:e297c5dc-->
:numref:`fig_mdl-opt-hb-eigenvalues` 以 $\kappa = 10$ 将这一证明可视化。左图中，主根的模长在整个复根区间上平直地保持在 $\sqrt\beta$。右图的复平面中，每个模态的根对都整齐地落在半径为 $\sqrt{\beta^\star} = 0.52$ 的圆周上，而梯度下降的实数乘子则横跨 $\pm 0.82$ 之间。通过允许特征根离开实轴，动量让陡峭与平缓模态共享同一个较小的模长，不再迫使平缓模态以 $1 - 2/\kappa$ 缓慢爬行。

<!--en:edabf38e-->
上述命题也解释了 :numref:`fig_mdl-opt-momentum-damping` 中三条轨迹的精确速率，其中 $\eta = 2/11$ 把两个模态置于 $\eta\lambda = 0.18$ 与 $1.82$。当 $\beta = 0.85$ 时，两模态都严格落在区间内，收缩率为 $\sqrt{0.85} = 0.92$，复根导致了螺旋过冲。能把慢模态纳入区间的最小 $\beta$ 为 $\beta = (1 - \sqrt{2/11})^2 \approx 0.33$，是该步长下的最快选择，收缩率达到 $0.57$。当 $\beta = 0.05$ 时，区间 $[0.60, 1.50]$ 同时错过了两个模态：慢模态得到实根 $0.81$，陡模态则得到一个每步变号的负实根——这种交替变号是连续时间物理振子绝不可能产生的。

<!--en:60006109-->
![$\kappa=10$ 示例上按 :eqref:`eq_mdl-opt-hb-tuning` 调参的重球动量。(a) 固定 $\beta$ 时，凡复根所在之处，较大根的模长均平直等于 $\sqrt\beta$；最优调参将两个极端模态放在该区间两端。(b) 在复平面上，每个模态的根对（按特征值 $\lambda$ 标注）都位于半径 $\sqrt{\beta^\star}=0.52$ 的圆周上，而梯度下降的因子铺展在实轴 $[-0.82,0.82]$ 上。极端模态为重根，从而在误差中引入因子 $k$。](../img/mdl-opt-hb-eigenvalues.svg)

<!--en:3134804e-->
需要注意，这一 $\sqrt\kappa$ 定理严格来说仅对二次函数成立。:citet:`Lessard.Recht.Packard.2016` 构造了一个一维、光滑、强凸的函数，在其上按 :eqref:`eq_mdl-opt-hb-tuning` 调参的重球动量从某些起点出发无法收敛，而是被困在稳定的极限环中（练习 :exref:`ex_mdl-gradient-based-optimization-heavy-ball-limit-cycle`）。因此，重球动量在深度学习中的广泛应用 :cite:`Sutskever.Martens.Dahl.ea.2013`，依托的是局部二次图像与经验成效，而非全局收敛定理。

<!--en:a3c89752-->
### Nesterov 超前加速

<!--en:80323b27-->
只需一处小改动就能找回全局保证：不在当前位置 $\mathbf{x}_k$ 计算梯度，而是在动量即将把我们带去的超前点 $\mathbf{x}_k + \beta\,\mathbf{v}_k$ 处计算梯度。**Nesterov 加速梯度** :cite:`Nesterov.1983` 的更新公式为

<!--en:bfc4090c-->
计算点的这一平移是它与重球动量的唯一区别。直观来看，如果动量即将把迭代点冲过最小值，超前点处的梯度就已经反向指向上坡，从而在过冲发生之前提前刹车。

<!--en:87987171-->
**命题（二次函数上的 Nesterov 方法）**。*设 $\kappa = L/\mu$。取 $\eta = 1/L$ 与 $\beta = (\sqrt\kappa - 1)/(\sqrt\kappa + 1)$，对特征值落在 $[\mu, L]$ 内的二次函数，每个模态的特征根模长都不超过 $1 - 1/\sqrt\kappa$，且在慢模态 $\lambda = \mu$ 处有二重根。于是误差满足上界 $C\,k\,(1 - 1/\sqrt\kappa)^k$。*

<!--en:2e92f57f-->
**证明**。在特征值为 $\lambda$ 的单个模态中，记 $a = 1 - \eta\lambda \in [0, 1 - 1/\kappa]$。速度更新化为 $v_{k+1} = a\beta v_k - \eta\lambda u_k$，从而 $u_{k+1} = a u_k + a\beta v_k$。代入 $v_k = u_k - u_{k-1}$ 得递推式 $u_{k+1} = (1 + \beta)a\,u_k - \beta a\,u_{k-1}$，其特征多项式 $z^2 - (1 + \beta)a\,z + \beta a$ 的判别式为 $a\,[(1 + \beta)^2 a - 4\beta]$。由 $\beta$ 的取法，有 $(1 + \beta)^2 = 4\kappa/(\sqrt\kappa + 1)^2$。在慢模态 $a = (\kappa - 1)/\kappa$ 处，方括号内等于 $4(\kappa - 1)/(\sqrt\kappa + 1)^2 - 4\beta = 4\beta - 4\beta = 0$，给出二重根 $(1 + \beta)a/2 = (\sqrt\kappa - 1)/\sqrt\kappa = 1 - 1/\sqrt\kappa$。所有更陡的模态都有更小的 $a$，使方括号严格为负，从而产生模长为 $\sqrt{\beta a} < \sqrt{\beta(1 - 1/\kappa)} = 1 - 1/\sqrt\kappa$ 的复根（当 $a = 0$ 时根为 $0$）。$\blacksquare$

<!--en:82d7778b-->
在二次函数上，Nesterov 的收缩因子在 $\kappa = 10$、$\kappa = 100$、$\kappa = 1000$ 时分别为 $0.684$、$0.900$ 和 $0.968$——略慢于重球动量的 $0.519$、$0.818$ 和 $0.939$，但保留了相同的 $\sqrt\kappa$ 缩放规律。关键在于，与重球动量不同，Nesterov 方法在超越二次函数后依然保持保证，这里直接给出结论（证明参见 :cite:`Nesterov.2018`）：在每个 $\mu$-强凸、$L$-光滑函数上，使用相同常数 $\beta$ 的 Nesterov 更新满足 $f(\mathbf{x}_k) - f^\star \le C\,(1 - 1/\sqrt\kappa)^k$。（注意量纲：此处界定的是函数值差距 $f - f^\star$，它随距离平方缩放，因此指数是二次命题中指数的一半。）在无强凸性的光滑凸函数上，调度 $\beta_k \to 1$ 可实现 $f(\mathbf{x}_k) - f^\star = O(1/k^2)$，优于梯度下降的 $O(1/k)$。更重要的是，这一速度在一般情况下无法超越：只要维数相对于迭代步数足够高，任何仅由历史梯度构造迭代点的方法在最坏情况下都无法突破 $O(1/k^2)$ 或 $\sqrt\kappa$ 依赖 :cite:`Nemirovski.Yudin.1983`。练习 :exref:`ex_mdl-gradient-based-optimization-first-order-lower-bound` 构造了证明这一极限的最坏情况函数。

<!--en:b3f46b77-->
现在来验证本节开头给出的迭代步数。在 $\mathrm{diag}(1, \kappa)$ 上从 $(1, 1)$ 出发，获得六位精度大约需要梯度下降走 $\tfrac{\kappa}{2}\log 10^6 \approx 6.9\,\kappa$ 步，而重球动量略多于 $6.9\sqrt\kappa$ 步。

<!--en:e88f2e82-->
表中结果印证了每一项预测。梯度下降的步数除以 $\kappa$ 始终钉在 $6.9$，在 $\kappa = 1000$ 时达到 $6{,}908$ 步，而重球动量仅用 $315$ 步便完成。注意重球动量的比值 $k/\sqrt\kappa$ 缓慢上漂（$8.5$、$9.3$、$10.0$），正是因为两个极端模态存在重根：其 $2\times 2$ 迭代矩阵构成一个 Jordan 块——即重特征值仅对应一个特征向量（:numref:`subsec_mdl-jordan`），其 $k$ 次幂会带出因子 $k$。修正后的预测 $k \approx \tfrac{\sqrt\kappa}{2}(\log 10^6 + \log k)$ 吻合得很紧（$8.6$、$9.2$、$9.8$），在 $\kappa = 10^4$ 时重球动量需要 $1{,}056$ 步，比值为 $10.6$（练习 :exref:`ex_mdl-gradient-based-optimization-write-heavy-ball-eqref`）。Nesterov 在 $\kappa = 1000$ 时的 $508$ 步稳稳落在两者之间，正如其收缩因子 $0.968$ 与重球动量 $0.939$ 所预测的那样。由于三种方法每步都只求一次梯度，动量带来的加速不增加任何梯度开销。然而，$\sqrt\kappa$ 也是单靠梯度所能企及的极限：根据一阶下界，在高维空间中任何只利用历史梯度的方法都无法超越它。要想彻底摆脱对 $\kappa$ 的依赖，就需要能够直接建模曲率的更新步（:numref:`sec_mdl-curvature-methods`）。

<!--en:30ac03ff-->
## 小结

<!--en:f3afa704-->
光滑性限定了梯度步能够被信任的距离：在 $L$-光滑目标上，下降保证最高可达 $\eta = 2/L$。在二次函数上，最佳固定步长每步将误差收缩 $(\kappa - 1)/(\kappa + 1)$，由于稳定性受最陡模态制约而进展受最平缓模态牵制，步数不得不随条件数 $\kappa$ 线性增长。动量使所有模态共享统一的收缩率 $\sqrt\beta$，其最优因子 $(\sqrt\kappa - 1)/(\sqrt\kappa + 1)$ 在不增加梯度开销的前提下将迭代次数从 $O(\kappa)$ 削减至 $O(\sqrt\kappa)$。在神经网络中，锐度会上升至所选步长对应的稳定上限 $2/\eta$，二次模型只能部分解释这一现象。仍有三个问题待解：当优化器直接建模曲率时能做到什么程度（:numref:`sec_mdl-curvature-methods`），驻点何时必然是全局最小值（:numref:`sec_mdl-convexity`），以及梯度带噪时会发生什么变化（:numref:`sec_mdl-stochastic-gradient-methods`）。

<!--en:2294243a-->
## 练习

<!--en:460959d6-->
1. **预条件下降方向**。:numref:`subsec_mdl-descent-directions` 中的命题用欧几里得范数衡量方向的长度。改用其他范数会得到不同的最速下降方向。
    1. 证明对任意正定矩阵 $\mathbf{P}$，$\mathbf{d} = -\mathbf{P}^{-1}\nabla f(\mathbf{x})$ 都是下降方向。
    1. 用 $\|\mathbf{d}\|_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P}\, \mathbf{d}}$ 衡量长度。证明在 $\|\mathbf{d}\|_{\mathbf{P}} = 1$ 上使 $\nabla f(\mathbf{x})^\top \mathbf{d}$ 最小化的方向正比于 $-\mathbf{P}^{-1}\nabla f(\mathbf{x})$，并指出哪个 $\mathbf{P}$ 能够恢复牛顿方向 $-\big(\nabla^2 f(\mathbf{x})\big)^{-1}\nabla f(\mathbf{x})$（这是 :numref:`sec_mdl-curvature-methods` 的主题）。变量代换 $\mathbf{u} = \mathbf{P}^{1/2}\mathbf{d}$ 可将问题化归为欧几里得情形。
   :exlabel:`ex_mdl-gradient-based-optimization-show-that-is-de`

<!--en:3a1f2474-->
1. [code] **光滑常数**。:eqref:`eq_mdl-opt-smoothness` 中的光滑常数 $L$ 界定了 $f$ 的曲率，对于逻辑回归损失可以直接由数据算出。
    1. 设 $f$ 二阶连续可微且 $L$-光滑。证明对所有 $\mathbf{x}$ 和 $\mathbf{v}$ 均有 $\|\nabla^2 f(\mathbf{x})\,\mathbf{v}\| \le L\,\|\mathbf{v}\|$，并由此推出每个 Hessian 特征值都落在 $[-L, L]$ 内。这补全了 :eqref:`eq_mdl-opt-smoothness` 之后所述等价关系的逆向证明。
    1. 考虑

       $$
       f(\mathbf{w}) = \frac1n \sum_{i=1}^n \log\big(1 + \exp(-y_i\, \mathbf{x}_i^\top \mathbf{w})\big) + \frac{\nu}{2}\|\mathbf{w}\|^2
       $$

       其中标签 $y_i = \pm 1$、$\nu = 0.1$——即我们将在 :numref:`subsec_mdl-why-not-newton` 的数据单元中使用的 `loss` 函数，这里 $\mathbf{x}_i^\top$ 是 $\mathbf{X} \in \mathbb{R}^{n \times d}$（$n = 200$，$d = 5$，各元素独立服从标准高斯分布）的第 $i$ 行。证明 $L = \lambda_{\max}(\mathbf{X}^\top \mathbf{X})/(4n) + \nu$ 是一个有效的光滑常数，且 Hessian 矩阵在 $\mathbf{w} = \mathbf{0}$ 处达到该上界。
    1. 对标准高斯 $200 \times 5$ 矩阵 $\mathbf{X}$ 及按 $P(y_i = 1) = 1/(1 + \exp(-\mathbf{x}_i^\top \mathbf{w}_{\mathrm{true}}))$ 抽样的标签 $y_i \in \{\pm 1\}$（其中 $\mathbf{w}_{\mathrm{true}} = (1, -2, 1.5, 0, 2)$）计算这一 $L$。每次抽样算出的结果都在 $0.4$ 附近；利用标准高斯矩阵满足 $\lambda_{\max}(\mathbf{X}^\top\mathbf{X})/n \approx (1 + \sqrt{d/n})^2$ 解释原因。统计从 $\mathbf{w} = \mathbf{0}$ 出发，取 $\eta = 0.5$（参考步长）与 $\eta = 1/L$ 分别需要多少步才能达到 $\|\nabla f(\mathbf{w})\| \le 10^{-10}$。哪一个更快？$\eta = 0.5$ 是否仍低于 $2/L$？
   :exlabel:`ex_mdl-gradient-based-optimization-smoothness-constants`

<!--en:93c3beac-->
1. [code] **四次函数上的梯度裁剪**。取 $f(x) = \tfrac14 x^4$ 及裁剪更新 $x \leftarrow x - \eta \min(1, c/|g|)\, g$，其中 $g = x^3$。
    1. 证明对所有 $x$ 都有 $3x^2 \le 4 + |x|^3$，并在 $|x| = 2$ 处取等号，从而 $f$ 以 $L_0 = 4$、$L_1 = 1$ 满足 :eqref:`eq_mdl-opt-relaxed-smoothness`。同时证明当 $L_1 = 0$ 时不存在任何有效的 $L_0$。
    1. 从 $x_0 = 3$ 出发，以 $\eta = 0.3$ 和 $c = 1$ 运行裁剪更新（未裁剪迭代在该步长下六步便达到 $6.5 \times 10^{103}$）。有多少步触发了裁剪？每一步将 $x$ 移动了多远？
    1. 证明只要 $\eta\, c^{2/3} < 2$，裁剪更新从任意起点 $x_0 \neq 0$ 出发都会在每一步缩小 $|x|$。分别讨论裁剪情形 $|x| > c^{1/3}$ 与未裁剪情形。为什么不加裁剪的任何固定步长都无法具备这一性质？
   :exlabel:`ex_mdl-gradient-based-optimization-relaxed-smoothness`

<!--en:b1602e0b-->
1. **其他范数下的最速下降**。● 练习 :exref:`ex_mdl-gradient-based-optimization-show-that-is-de`b 使用由内积诱导的范数 $\|\cdot\|_{\mathbf{P}}$ 衡量长度。并非来自内积的范数会产生截然不同的最陡方向。
    1. 分别求 $\nabla f(\mathbf{x})^\top \mathbf{d}$ 在 $\|\mathbf{d}\|_\infty = 1$ 与 $\|\mathbf{d}\|_1 = 1$ 上的最小值点及其最小斜率，并说明各自在何时唯一。
    1. 设参数为矩阵，其梯度 $\mathbf{G}$ 的精简奇异值分解为 $\mathbf{G} = \mathbf{U}\, \mathrm{diag}(\sigma_i)\, \mathbf{V}^\top$，方向 $\mathbf{D}$ 的方向斜率为 $\operatorname{tr}(\mathbf{G}^\top \mathbf{D})$，并以谱范数 $\|\mathbf{D}\|_2$ 衡量长度。证明在 $\|\mathbf{D}\|_2 \le 1$ 上的最小斜率为 $-\sum_i \sigma_i$，并在 $\mathbf{D} = -\mathbf{U} \mathbf{V}^\top$ 处达到——这正是 Muon 施加于其动量矩阵的极因子（:numref:`sec_muon`）。将斜率改写为 $\operatorname{tr}(\mathbf{G}^\top \mathbf{D}) = \sum_i \sigma_i\, \mathbf{u}_i^\top \mathbf{D}\, \mathbf{v}_i$ 是有用的第一步。这是 :citet:`Bernstein.Newhouse.2024` 提出的最速下降视角。
   :exlabel:`ex_mdl-gradient-based-optimization-steepest-other-norms`

<!--en:a6a20331-->
1. [code] **重球动量：重根与因子 $k$**。● 将重球动量 :eqref:`eq_mdl-opt-heavy-ball` 应用于 $f(u) = \tfrac{\lambda}{2} u^2$。
    1. 将单次迭代写成状态 $(u_k, u_{k-1})$ 上的线性映射，证明其 $2 \times 2$ 矩阵的特征多项式正是 :eqref:`eq_mdl-opt-hb-char-poly`。
    1. 在调参 :eqref:`eq_mdl-opt-hb-tuning` 下，两个极端模态分别具有重特征值 $\sqrt{\beta^\star}$ 与 $-\sqrt{\beta^\star}$。证明此时该矩阵仅有一个特征向量，且 Jordan 块 $\left(\begin{smallmatrix}\rho&1\\0&\rho\end{smallmatrix}\right)$ 的 $k$ 次幂在对角线上方具有元素 $k\rho^{k-1}$。
    1. 利用 $\|\mathbf{e}_k\| \approx k\rho^k$ 与 $\log(1/\rho) \approx 2/\sqrt\kappa$，对 $\epsilon = 10^{-6}$ 及 $\kappa \in \{10, 100, 1000\}$ 数值求解 $k = \tfrac{\sqrt\kappa}{2}\big(\log\tfrac1\epsilon + \log k\big)$，并将 $k/\sqrt\kappa$ 与动量代码单元中的一列数字 $8.5$、$9.3$、$10.0$ 进行比较。
    1. 在 $\kappa = 10^4$ 下运行动量代码单元的重球动量，将步数与你的预测对比。解释为何当 $\kappa$ 增大时，比值 $k/\sqrt\kappa$ 永远不会收敛到常数。
   :exlabel:`ex_mdl-gradient-based-optimization-write-heavy-ball-eqref`

<!--en:743268cd-->
1. [code] **超越二次函数的重球动量**。● :citet:`Lessard.Recht.Packard.2016` 通过如下梯度定义了一个一维函数：

   $$
   \nabla f(x) = \begin{cases} 25x, & x < 1, \\ x + 24, & 1 \le x < 2, \\ 25x - 24, & x \ge 2. \end{cases}
   $$

    1. 证明 $f$ 是 $\mu = 1$ 的 $\mu$-强凸函数且是 $L = 25$ 的 $L$-光滑函数。
    1. 以零初始速度从 $x_0 = 3.3$ 出发，按调参 :eqref:`eq_mdl-opt-hb-tuning` 运行重球动量 $300$ 步；同时从同一起点以 $\eta = 1/L$ 和 $\beta = (\sqrt{\kappa} - 1)/(\sqrt{\kappa} + 1)$（其中 $\kappa = L/\mu$）运行 Nesterov 方法 :eqref:`eq_mdl-opt-nesterov`。画出两种方法的 $x_k$ 随 $k$ 变化的曲线。
    1. 重球迭代点趋近一个三周期循环，该循环两次访问 $x < 1$ 分段、一次访问 $x \ge 2$ 分段。将跨越这些分段的重球更新写成关于三个循环点的线性方程组，求解之并与仿真结果对照。
    1. 在 $[-6, 6]$ 的网格起点上重复运行重球动量，报告落入该循环的起点比例。$f$ 的每一段都是曲率在 $[\mu, L]$ 内的二次函数；为什么 :eqref:`eq_mdl-opt-hb-rate` 背后的逐模态分析不能直接套用到 $f$ 上？
   :exlabel:`ex_mdl-gradient-based-optimization-heavy-ball-limit-cycle`

<!--en:f6efc0e8-->
1. [code] **一阶方法的下界**。● 本题依照 :citet:`Nesterov.2018` 的构造，推导 :numref:`subsec_mdl-momentum-acceleration` 所引用的 :citet:`Nemirovski.Yudin.1983` 下界中的 $O(1/k^2)$ 部分（光滑凸情形）。此处一阶方法指任何满足 $\mathbf{x}_k \in \mathbf{x}_0 + \mathrm{span}\{\nabla f(\mathbf{x}_0), \ldots, \nabla f(\mathbf{x}_{k-1})\}$ 的算法；取 $\mathbf{x}_0 = \mathbf{0}$。对 $p \le d$，令 $\mathbf{A}_p \in \mathbb{R}^{d \times d}$ 除左上角 $p \times p$ 子块外全为零，该子块为三对角矩阵，主对角线为 $2$、两条次对角线为 $-1$，定义

   $$
   f_p(\mathbf{x}) = \frac{L}{4} \left( \tfrac12\, \mathbf{x}^\top \mathbf{A}_p\, \mathbf{x} - x_1 \right).
   $$

    1. 证明 $f_p$ 是凸的且 $L$-光滑。
    1. 证明若 $\mathbf{x}$ 支集落在前 $j$ 个坐标上，则 $\nabla f_p(\mathbf{x})$ 支集落在前 $j + 1$ 个坐标上。由此推出每个一阶方法的第 $k$ 个迭代点支集均落在前 $k$ 个坐标上。
    1. 证明 $f_p$ 的最小值点满足 $x_i^\star = 1 - i/(p+1)$（$i \le p$）且其余分量为零，最小值为 $-\frac{L}{8}\big(1 - \frac{1}{p+1}\big)$，并有 $\|\mathbf{x}^\star\|^2 \le (p+1)/3$。
    1. 设 $2k + 1 \le d$。函数 $f_{2k+1}$ 与 $f_k$ 在所有支集位于前 $k$ 个坐标的向量上取值一致。利用这一事实证明，对 $f_{2k+1}$ 运行的每个一阶方法都满足（$\mathbf{x}^\star$ 为 $f_{2k+1}$ 的最小值点）

       $$
       f_{2k+1}(\mathbf{x}_k) - \min f_{2k+1} \;\ge\; \frac{3L\, \|\mathbf{x}_0 - \mathbf{x}^\star\|^2}{32\,(k+1)^2}.
       $$

       由于构造要求 $d \ge 2k + 1$，该下界大致支配前 $d/2$ 次迭代。在固定维数 $d$ 下，长时间运行最终可能获得更好的渐近表现，但对维数高达数百万的神经网络而言，这一限制从不构成掣肘。
    1. 对 $k \in \{5, 10, 25, 50, 100, 200, 400\}$，在 $d = 2k + 1$ 的 $f_{2k+1}$ 上分别运行 $k$ 步 $\eta = 1/L$ 的梯度下降，以及取 $\eta = 1/L$、第 $j = 1, 2, \ldots$ 步用 $\beta_j = (j-1)/(j+2)$ 的 Nesterov 更新 :eqref:`eq_mdl-opt-nesterov`，将各自的次优差距除以该下界。哪一个比值随 $k$ 增长仍保持有界？
   :exlabel:`ex_mdl-gradient-based-optimization-first-order-lower-bound`

<!--en:c7a7842b-->
1. [code] **带动量的稳定性边缘**。●● :citet:`Cohen.Kaur.Li.ea.2021` 报告，加入动量后锐度会稳定在迥异于 $2/\eta$ 的阈值处。
    1. 利用练习 :exref:`ex_mdl-gradient-based-optimization-write-heavy-ball-eqref`a 中的迭代矩阵，证明 $0 \le \beta < 1$ 时重球动量 :eqref:`eq_mdl-opt-heavy-ball` 在 $f(x) = \tfrac{\lambda}{2} x^2$ 上收敛当且仅当 $0 < \eta\lambda < 2 + 2\beta$。推导 Nesterov 更新 :eqref:`eq_mdl-opt-nesterov` 对应的稳定区间。
    1. 修改 :numref:`subsec_gd-edge-of-stability` 中的稳定性边缘实验，对 $\beta \in \{0.25, 0.5\}$ 分别用重球动量与 Nesterov 更新训练，为每次运行选择使预测阈值落在 $5$ 到 $12$ 之间的步长。对照 $2/\eta$ 与你在 (a) 中求出的阈值追踪锐度变化。
    1. 锐度最终稳定在哪个阈值处？当带动量训练并依据初始化时测得的锐度来选定 $\eta$ 时，这意味着什么？
   :exlabel:`ex_mdl-gradient-based-optimization-edge-of-stability-momentum`

<!--en:5e70b3c6-->
[讨论](https://d2l.discourse.group/t/36828)

<!--en:5b12aebe-->
梯度下降与曲率<br>**最速下降 · L-光滑性 · 下降引理 · 条件数 · 重球动量与 Nesterov 动量**

<!--en:8adc0246-->
::: {.slide title="同一条下坡方向，三种步长"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:9d674010-->
在 $f(x, y) = \tfrac12(x^2 + 10y^2)$ 上从 $\mathbf{x}_0 = (2, 1)$（$f = 7, \nabla f = (2, 10)$）出发，$-\nabla f$ 固定了方向，$\eta$ 决定步长：

<!--en:f335525c-->
- **过于保守（$\eta = 0.01$）**：移至 $(1.98, 0.90)$，$f = 6.01$——安全但慢得令人煎熬。

<!--en:54bcab67-->
- **恰到好处（$\eta = 0.10 = 1/L$）**：一步消除陡峭的 $y$ 模态（$f = 1.62$），而平缓的 $x$ 模态每步仅按 $0.9\times$ 缓慢收缩。

<!--en:d07795f0-->
- **过于激进（$\eta = 0.25 > 2/L$）**：冲过陡壁落至 $(1.50, -1.50)$（$f = 12.38$）并开始发散。

<!--en:785823e8-->
::: {.slide title="一阶泰勒模型与下降方向"}

<!--en:1558a39d-->
[最速下降]{.kicker}

<!--en:4ad15dd3-->
沿单位向量 $\|\mathbf{d}\| = 1$ 对微小 $\eta > 0$ 在 $\mathbf{x}$ 处展开 $f$：

<!--en:b83b23ef-->
- **下降半空间**：凡满足 $\nabla f(\mathbf{x})^\top \mathbf{d} < 0$ 的方向，对充分小的 $\eta > 0$ 都能降低 $f$。

<!--en:0a446eeb-->
- **Cauchy–Schwarz 最优性**：$\nabla f(\mathbf{x})^\top \mathbf{d} \ge -\|\nabla f(\mathbf{x})\|$，由 $\mathbf{d}^\star = -\nabla f(\mathbf{x}) / \|\nabla f(\mathbf{x})\|$ 唯一达到。

<!--en:295b0f85-->
::: {.slide title="比较有限步长下的方向斜率"}

<!--en:1558a39d-2-->
[最速下降]{.kicker}

<!--en:d5a70980-->
在 $f(x, y) = \tfrac12(x^2 + 10y^2)$ 的 $(2, 1)$ 处，归一化负梯度为 $(-0.196, -0.981)$，方向斜率为 $-\|\nabla f\| = -10.198$。在短步 $\eta = 0.01$ 上，实际损失变化与 $\eta \nabla f^\top \mathbf{d}$ 的误差在 $1\%$ 以内：

<!--en:03f82dcf-->
仅凭可微性只能保证*无穷小*步长下的下降。要认证有限步长 $\eta > 0$，必须限制梯度沿该步的变化速度。

<!--en:134dbb59-->
::: {.slide title="L-光滑性与全局二次上界"}

<!--en:b16fe7c7-->
[光滑性]{.kicker}

<!--en:622308cc-->
若可微函数 $f$ 的梯度是 $L$-Lipschitz 的（$\|\nabla f(\mathbf{x}) - \nabla f(\mathbf{y})\| \le L\|\mathbf{x} - \mathbf{y}\|$），则称其为 **$L$-光滑**的：

<!--en:65229589-->
- **Hessian 检验**：对 $C^2$ 函数，$L$-光滑性成立当且仅当 $\nabla^2 f(\mathbf{x})$ 的所有特征值均落在 $[-L, L]$ 内。

<!--en:fa0b58ec-->
- **几何保证**：$f$ 的图像高出其切平面的幅度不会超过各向同性抛物面 $\tfrac{L}{2}\|\mathbf{y} - \mathbf{x}\|^2$。

<!--en:f63f3e6b-->
::: {.slide title="下降引理与 2/L 步长上限"}

<!--en:b16fe7c7-2-->
[光滑性]{.kicker}

<!--en:32fa87b0-->
将梯度下降更新 $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\,\mathbf{g}_k$（其中 $\mathbf{g}_k = \nabla f(\mathbf{x}_k)$）代入二次上界，即得**下降引理**：

<!--en:52f4830a-->
- **线性收益对曲率惩罚**：一阶下降 $-\eta\|\mathbf{g}_k\|^2$ 在小 $\eta$ 时占优，而最坏情况曲率惩罚 $+\tfrac{L}{2}\eta^2\|\mathbf{g}_k\|^2$ 随 $\eta$ 二次增长。

<!--en:d348b669-->
- **严格下降窗口**：因子 $\eta(1 - L\eta/2)$ 严格为正当且仅当 $0 < \eta < 2/L$。在 $\eta = 2/L$ 处，线性收益与曲率惩罚完全抵消。

<!--en:f670969c-->
- **最坏情况最优步长**：最小化二次上界选出 $\eta = 1/L$，保证每步至少下降 $f(\mathbf{x}_{k+1}) \le f(\mathbf{x}_k) - \tfrac{1}{2L}\|\mathbf{g}_k\|^2$。

<!--en:3cb4d066-->
::: {.slide title="沿步长方向可视化二次上界"}

<!--en:b16fe7c7-3-->
[光滑性]{.kicker}

<!--en:9803d732-->
在 $f(x,y) = \tfrac12(x^2 + 10y^2)$ 上从 $(2, 1)$ 出发，有 $L = 10$ 且 $\|\mathbf{g}_0\|^2 = 104$：

<!--en:f4683ca5-->
- 在 $\eta = 1/L = 0.1$ 处，上界保证 $f \le 1.8$，实际一步降至 $1.62$。

<!--en:91263d23-->
- 超过 $2/L = 0.2$ 后，上界超过 $f(\mathbf{x}_0) = 7$，而在 $\eta = 0.25$ 处实际损失升至 $12.375$。

<!--en:d608d0b7-->
::: {.slide title="无凸性假设下寻找驻点"}

<!--en:1f829d82-->
[非凸保证]{.kicker}

<!--en:1b650644-->
即便在非凸曲面上，只要 $f$ 有下界 $f_{\mathrm{low}}$，单靠下降引理也能阻止梯度范数无限期保持很大：

<!--en:f6d74da4-->
- **裂项累加每步下降**：取 $\eta = 1/L$，将下降引理改写为 $\|\mathbf{g}_k\|^2 \le 2L\big(f(\mathbf{x}_k) - f(\mathbf{x}_{k+1})\big)$ 并对 $k = 0, \ldots, K-1$ 求和：
  $$\sum_{k=0}^{K-1} \|\nabla f(\mathbf{x}_k)\|^2 \le 2L\big(f(\mathbf{x}_0) - f(\mathbf{x}_K)\big) \le 2L\big(f(\mathbf{x}_0) - f_{\mathrm{low}}\big)$$

<!--en:0f81be53-->
- **次线性驻点收敛率**：因为 $K$ 步中的最小值不超过均值，因此有
  $$\min_{0 \le k < K} \|\nabla f(\mathbf{x}_k)\|^2 \le \frac{2L\big(f(\mathbf{x}_0) - f_{\mathrm{low}}\big)}{K}$$

<!--en:e7121176-->
前 $K$ 个迭代点中至少有一个满足 $\|\nabla f(\mathbf{x}_k)\| = O(1/\sqrt{K})$，这仅依赖 $L$-光滑性与目标函数有下界。

<!--en:164aba61-->
::: {.slide title="为什么驻点不保证最小值"}

<!--en:4585c242-->
[非凸陷阱]{.kicker}

<!--en:877ea37d-->
没有凸性时，$\nabla f(\mathbf{x}) = \mathbf{0}$ 无法区分最小值与鞍点：

<!--en:3287f79a-->
- **鞍点陷阱**：$f(x, y) = \tfrac12 x^2 + \cos y$ 下界为 $-1$ 且全局 $1$-光滑（$\nabla^2 f = \mathrm{diag}(1, -\cos y)$）。

<!--en:da125a4d-->
- **一步停滞**：以 $\eta = 1/L = 1$ 从 $(1, 0)$ 出发，梯度下降一步走到 $(0, 0)$，此处 $\nabla f(0, 0) = \mathbf{0}$。

<!--en:8f60dbb2-->
- **次优平台**：GD 永久停在鞍点 $f(0, 0) = +1$，比全局最小值 $f(0, \pi) = -1$ 高出两个单位。

<!--en:0e41449b-->
- **零测度巧合**：只有位于直线 $y = 0$ 上的起点会落入此处；从任意微小 $y_0 \neq 0$ 出发，GD 都会逃离并收敛到最小值。

<!--en:aa97340c-->
::: {.slide title="回溯线搜索与 Armijo 准则"}

<!--en:f4b57e7c-->
[自适应步长]{.kicker}

<!--en:a65dfbd5-->
当 $L$ 未知或随位置变化时（例如 $f(x) = \tfrac14 x^4$），**回溯线搜索**不断将试探步长折半 $\eta \leftarrow \eta/2$，直至满足 Armijo 条件（$c \in (0, 1)$）：

<!--en:510cf596-->
- **充分下降**：只要实际损失下降量达到线性泰勒预测下降量的 $c$ 倍即接受 $\eta$。

<!--en:3554e19a-->
- **自动终止**：一旦 $\eta \le 2(1-c)/L_{\mathrm{loc}}$ 必然通过，返回 $\eta \ge \min(\eta_0, (1-c)/L_{\mathrm{loc}})$，无需预先知道 $L_{\mathrm{loc}}$。

<!--en:5397076d-->
::: {.slide title="四次碗函数上的回溯与固定步长"}

<!--en:f4b57e7c-2-->
[自适应步长]{.kicker}

<!--en:9d711c29-->
在 $f(x) = \tfrac14 x^4$ 上从 $x_0 = 3$ 出发并取 $c = \tfrac12$，更新 $x \mapsto x(1 - \eta x^2)$ 收缩 $|x|$ 当且仅当 $\eta x_0^2 < 2$（$\eta < 2/9 \approx 0.22$），而 $x_0 = 3$ 处的局部曲率为 $f''(3) = 27$：

<!--en:86185a52-->
固定步长 $\eta = 0.3$（在原点附近安全）从 $x_0 = 3$ 出发 $6$ 步内即爆炸至 $6.5 \times 10^{103}$。回溯从 $\eta = 0.031 < 1/27$ 起步，并在迭代点进入原点附近较平坦区域后自动倍增 $\eta$。

<!--en:46e40197-->
::: {.slide title="二次模型与条件数"}

<!--en:d5f2d7c0-->
[二次几何]{.kicker}

<!--en:2ce7919d-->
在任意具有正定 Hessian 矩阵 $\mathbf{A} = \nabla^2 f(\mathbf{x}^\star) \succ \mathbf{0}$ 的严格局部最小值 $\mathbf{x}^\star$ 附近，将 $\mathbf{x}^\star$ 平移到原点即得标准二次模型：

<!--en:c5c1f4de-->
- **谱**：$0 < \lambda_{\min} = \lambda_1 \le \cdots \le \lambda_d = \lambda_{\max} = L$。

<!--en:5d5cf9bd-->
- **条件数**：$\kappa = \lambda_{\max} / \lambda_{\min} \ge 1$ 度量最陡与最平曲率之比（温和碗函数上 $\kappa = 10$，本章基准上 $\kappa = 1000$）。

<!--en:7a6770fd-->
::: {.slide title="谱解耦为标量递推"}

<!--en:d5f2d7c0-2-->
[二次几何]{.kicker}

<!--en:b3282647-->
由于 $\nabla f(\mathbf{x}) = \mathbf{A}\mathbf{x}$，梯度下降施加线性算子 $\mathbf{x}_{k+1} = (\mathbf{I} - \eta\mathbf{A})\mathbf{x}_k$。在 $\mathbf{A}$ 的标准正交特征基中以坐标 $u_i^{(k)}$ 展开 $\mathbf{x}_k$，可将 $d$ 个变量完全解耦：

<!--en:655459b9-->
- **精确稳定上限**：所有模态都收缩当且仅当对所有 $i$ 有 $|1 - \eta\lambda_i| < 1$，即 $0 < \eta < 2/\lambda_{\max} = 2/L$。因此下降引理的充分阈值 $2/L$ 在二次函数上也是*严格必要*的。

<!--en:380f7444-->
- **谱半径支配速度**：最坏情况误差范数按 $\rho(\eta)^k$ 衰减，其中 $\rho(\eta) = \max_i |1 - \eta\lambda_i| = \max\big(|1 - \eta\lambda_{\min}|,\, |1 - \eta\lambda_{\max}|\big)$ 由两个极端特征值决定。

<!--en:c47d427b-->
::: {.slide title="跨过稳定上限扫描步长"}

<!--en:d5f2d7c0-3-->
[二次几何]{.kicker}

<!--en:2d4d976f-->
在 $\mathbf{A} = \mathrm{diag}(1, 10)$ 上从 $\mathbf{x}_0 = (1, 1)$ 出发，稳定上限为 $2/\lambda_{\max} = 0.20$：

<!--en:0f2f8d0d-->
- 在 $\eta = 0.10 = 1/L$ 处，陡模态 $1$ 步归零（$1 - 10\eta = 0$），但慢模态以 $1 - \eta = 0.90$ 缓慢爬行。

<!--en:7acf753a-->
- 在 $\eta = 2/11 \approx 0.182$ 处，两个模态均按 $9/11 \approx 0.818$ 收缩（$+9/11$ 与 $-9/11$），将 $60$ 步误差降低两个数量级。

<!--en:e19e9cb5-->
::: {.slide title="最优固定步长平衡极端模态"}

<!--en:d5f2d7c0-4-->
[二次几何]{.kicker}

<!--en:d1d8cfda-->
因为 $\lambda \mapsto |1 - \eta\lambda|$ 在 $[\lambda_{\min}, \lambda_{\max}]$ 上呈 V 形，使两端点收缩幅度齐平即可最小化 $\rho(\eta)$：

<!--en:e2cebd80-->
- **最优收缩率**：
  $$\rho(\eta^\star) = \frac{\kappa - 1}{\kappa + 1} \approx 1 - \frac{2}{\kappa}$$

<!--en:2f34e9ee-->
- **线性迭代复杂度**：达到 $\|\mathbf{x}_k\| \le \epsilon\|\mathbf{x}_0\|$ 需要 $k \approx \frac{\kappa}{2}\log\frac{1}{\epsilon}$ 步（$\kappa=10$ 时为 $69$ 步，$\kappa=1000$ 时为 $6{,}908$ 步）。

<!--en:db51c521-->
::: {.slide title="稳定性边缘上的神经网络训练"}

<!--en:1977ae3e-->
[深度学习动力学]{.kicker}

<!--en:db920d74-->
- **渐进锐化**：深度网络的全批量 GD 训练中，最大 Hessian 锐度 $\lambda_{\max}(\nabla^2 f(\mathbf{x}_k))$ 持续上升，直至触及稳定上限 $2/\eta$ 并在附近徘徊。

<!--en:87430ab3-->
- **损失尖峰成因**：一旦 $\lambda_{\max} > 2/\eta$，最大模态乘子 $1 - \eta\lambda_{\max} < -1$ 会以递增振幅震荡。

<!--en:995af7ff-->
- **超越二次的自稳定**：三阶泰勒项将震荡与变化的曲率耦合，把迭代点推向 $\lambda_{\max} \approx 2/\eta$ 的较平坦区域。

<!--en:d5878e84-->
::: {.slide title="凸性如何升级收敛保证"}

<!--en:612a075e-->
[速率层级]{.kicker}

<!--en:94274138-->
为 $f$ 增加结构假设，可将梯度下降（$\eta = 1/L$）的保证从局部驻点提升至全局最优与几何收敛：

<!--en:7b13f436-->
| 目标函数类别 | 数学假设 | $\eta = 1/L$ 时的保证速率 | 达到精度 $\epsilon$ 的步数 |

<!--en:c1468507-->
| **光滑非凸** | $\nabla f$ 为 $L$-Lipschitz，$f \ge f_{\mathrm{low}}$ | $\min_{k < K}\|\nabla f(\mathbf{x}_k)\|^2 \le \frac{2L(f_0 - f_{\mathrm{low}})}{K}$ | $O(1/\epsilon^2)$（使 $\|\nabla f\| \le \epsilon$） |

<!--en:b5cf2347-->
| **光滑凸** | $L$-光滑且 $\nabla^2 f(\mathbf{x}) \succeq \mathbf{0}$ | $f(\mathbf{x}_k) - f^\star \le \frac{L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2}{2k}$ | $O(1/\epsilon)$（使 $f - f^\star \le \epsilon$） |

<!--en:71e414ea-->
| **强凸** | $\mu\mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L\mathbf{I}$（$\kappa = L/\mu$） | $f(\mathbf{x}_k) - f^\star \le (1 - 1/\kappa)^k(f_0 - f^\star)$ | $O(\kappa \log(1/\epsilon))$ |

<!--en:8e11488b-->
| **$\eta^\star$ 下的二次函数** | $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$，$\eta^\star = \frac{2}{\mu + L}$ | $f(\mathbf{x}_k) - f^\star \le \bigl(\frac{\kappa - 1}{\kappa + 1}\bigr)^{2k}(f_0 - f^\star)$ | $\approx \frac{\kappa}{4}\log(1/\epsilon)$（针对 $f - f^\star$） |

<!--en:b81f2fe0-->
::: {.slide title="重球动量：带记忆的速度"}

<!--en:331a968b-->
[动量]{.kicker}

<!--en:e24ed384-->
梯度下降需要 $O(\kappa)$ 步，因为无记忆的单步更新无法在不拖慢平缓方向的前提下抑制陡峭震荡。Polyak 的**重球动量**维护指数加权速度 $\mathbf{v}_k$，并以 $\mathbf{x}_{k+1} = \mathbf{x}_k + \mathbf{v}_{k+1}$ 更新：

<!--en:faff339e-->
- **两步递推**：消去 $\mathbf{v}_k = \mathbf{x}_k - \mathbf{x}_{k-1}$ 得 $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\nabla f(\mathbf{x}_k) + \beta(\mathbf{x}_k - \mathbf{x}_{k-1})$。

<!--en:48d9cbf3-->
- **双重作用**：沿陡壁反向交替的梯度相互抵消；沿平缓谷底同向的梯度不断累加提速。

<!--en:87de0bb8-->
::: {.slide title="动量模态的特征多项式"}

<!--en:e4b5ea71-->
[动量分析]{.kicker}

<!--en:918df085-->
在二次函数 $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 的特征基中，特征值为 $\lambda$ 的模态 $u_k$ 服从二阶线性递推 $u_{k+1} = (1 + \beta - \eta\lambda)u_k - \beta u_{k-1}$。代入 $u_k = z^k$ 得特征方程：

<!--en:7c0f438d-->
- **共轭复根区间**：判别式 $(1 + \beta - \eta\lambda)^2 - 4\beta$ 非正当且仅当：
  $$(1 - \sqrt{\beta})^2 \le \eta\lambda \le (1 + \sqrt{\beta})^2$$

<!--en:0d95b1e5-->
- **模长齐平**：当两根 $z, \bar{z}$ 为共轭复数时，其乘积等于常数项 $z\bar{z} = |z|^2 = \beta$，因此**无论 $\lambda$ 取何值，两根模长均为 $|z| = \sqrt{\beta}$**。

<!--en:fbc84172-->
- **端点重根**：在两个边界 $\eta\lambda = (1 \pm \sqrt{\beta})^2$ 处，重实根 $z = \pm\sqrt{\beta}$ 引入线性前因子 $|u_k| \le C\,k\,\beta^{k/2}$。

<!--en:276c8073-->
::: {.slide title="最优重球调参与 √κ 规律"}

<!--en:e4b5ea71-2-->
[动量分析]{.kicker}

<!--en:532cab75-->
将极端特征值 $\lambda_{\min}$ 与 $\lambda_{\max}$ 恰好放在复根区间端点 $\eta\lambda_{\min} = (1 - \sqrt{\beta})^2$ 和 $\eta\lambda_{\max} = (1 + \sqrt{\beta})^2$，即可取步长 $\eta_{\mathrm{HB}} = 4 / (\sqrt{\lambda_{\max}} + \sqrt{\lambda_{\min}})^2$，迫使所有模态落在半径为 $\sqrt{\beta^\star}$ 的圆周上：

<!--en:f57e51b6-->
- **加速收缩率**：每个模态均以如下速率收缩
  $$\rho_{\mathrm{HB}} = \sqrt{\beta^\star} = \frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1} \approx 1 - \frac{2}{\sqrt{\kappa}}$$

<!--en:ffa67498-->
- **加速比**：迭代复杂度从 $O(\kappa\log\tfrac{1}{\epsilon})$ 降至 $O(\sqrt{\kappa}\log\tfrac{1}{\epsilon})$。

<!--en:7b77af16-->
::: {.slide title="Nesterov 加速与全局保证"}

<!--en:fbc4ca8c-->
[加速方法]{.kicker}

<!--en:9d86986d-->
**Nesterov 加速梯度**在超前点 $\tilde{\mathbf{x}}_k = \mathbf{x}_k + \beta\mathbf{v}_k$ 处计算 $\nabla f$：

<!--en:52deeb4f-->
- **超前制动**：若动量即将把迭代点推上坡，$\nabla f(\tilde{\mathbf{x}}_k)$ 会提前反向指向并在过冲*之前*刹车。

<!--en:6fbfbee4-->
- **极小极大最优速率**：在所有 $L$-光滑、$\mu$-强凸目标上全局达到 $O(\sqrt{\kappa}\log(1/\epsilon))$，在光滑凸目标上达到 $O(1/k^2)$（匹配 Nemirovski–Yudin 下界）。

<!--en:9f8aa561-->
::: {.slide title="跨 κ 基准测试迭代缩放规律"}

<!--en:63718f6d-->
[实验验证]{.kicker}

<!--en:58a88bb3-->
在 $\mathrm{diag}(1, \kappa)$ 上从 $(1, 1)$ 出发，测量达到 $\|\mathbf{x}_k\| \le 10^{-6}\|\mathbf{x}_0\|$ 所需的精确迭代步数，验证了线性 $\kappa$ 与 $\sqrt{\kappa}$ 缩放规律：

<!--en:68e0af14-->
- **梯度下降**始终钉在 $k/\kappa \approx 6.9$（$\kappa = 1000$ 时为 $6{,}908$ 步）。

<!--en:349bfd98-->
- **重球动量**在 $\kappa = 1000$ 时仅用 $315$ 步；由于 Jordan 块重根前因子 $k\rho_{\mathrm{HB}}^k$，比值 $k/\sqrt{\kappa}$ 略微上漂（$8.5$ $\to$ $10.0$），与 $k \approx \frac{\sqrt{\kappa}}{2}(\log 10^6 + \log k)$ 吻合。

<!--en:feabfc93-->
::: {.slide title="概念检验：步长与动量速率"}

<!--en:26a317d8-->
[检验理解]{.kicker}

<!--en:500bb39c-->
考虑二次目标 $f(x_1, x_2) = \tfrac12(x_1^2 + 100\,x_2^2)$，其特征值为 $\lambda_{\min} = 1$、$\lambda_{\max} = 100$（$\kappa = 100$）：

<!--en:afa3b209-->
1. 梯度下降的最大稳定学习率、最优固定步长 $\eta^\star$ 以及单步收缩因子 $\rho(\eta^\star)$ 分别是多少？

<!--en:3abbe8ed-->
2. 将 $\|\mathbf{x}_k\|$ 缩小 $10^{-6}$ 倍大约需要多少步梯度下降？

<!--en:78cc9e20-->
3. 调好参数的重球动量能达到多大的收缩因子 $\rho_{\mathrm{HB}}$？计入重根对数项后大约需要多少步？

<!--en:fa08144f-->
**解答**：**(1)** 稳定上限：$2/L = 0.02$。最优步长：$\eta^\star = 2/(1 + 100) = 2/101 \approx 0.0198$。收缩因子：$\rho(\eta^\star) = 99/101 \approx 0.9802$。**(2)** $\log(10^6)/\log(101/99) \approx \frac{100}{2}\ln(10^6) \approx 691$ 步。**(3)** 因 $\sqrt{\kappa} = 10$，$\rho_{\mathrm{HB}} = (10 - 1)/(10 + 1) = 9/11 \approx 0.818$。纯几何衰减预测 $69$ 步，重根因子 $k\rho_{\mathrm{HB}}^k$ 额外增加 $\frac{\sqrt{\kappa}}{2}\ln k \approx 24$ 步，与实测的 $93$ 步吻合。

<!--en:fdd970e4-->
::: {.slide title="小结：一阶方法与曲率"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:96a945e3-->
| 方法 / 概念 | 更新规则 / 公式 | 收缩率 / 保证 | 核心要点 |

<!--en:0a0b4b5e-->
| **下降引理** | $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\mathbf{g}_k$，$0 < \eta < 2/L$ | $\Delta f \le -\eta(1 - L\eta/2)\|\mathbf{g}_k\|^2$ | 最陡曲率 $L$ 将安全步长封顶在 $2/L$ |

<!--en:af29671f-->
| **回溯（Armijo）** | 折半 $\eta$ 直至 $f(\mathbf{x} - \eta\mathbf{g}) \le f(\mathbf{x}) - c\eta\|\mathbf{g}\|^2$ | 找到 $\eta \ge \min(\eta_0, (1-c)/L_{\mathrm{loc}})$ | 无需知道 $L$ 即可自适应局部曲率 |

<!--en:afbea15c-->
| **最优固定步长 GD** | $\eta^\star = \frac{2}{\lambda_{\min} + \lambda_{\max}}$ | $\rho_{\mathrm{GD}} = \frac{\kappa - 1}{\kappa + 1} \approx 1 - \frac{2}{\kappa}$ | 迭代次数随条件数 $\kappa = L/\mu$ 线性增长 |

<!--en:e05fbbf9-->
| **重球动量** | $\mathbf{v}_{k+1} = \beta^\star\mathbf{v}_k - \eta_{\mathrm{HB}}\mathbf{g}_k$ | $\rho_{\mathrm{HB}} = \frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1} \approx 1 - \frac{2}{\sqrt{\kappa}}$ | 复根使所有模态的模长齐平于 $\sqrt{\beta^\star}$ |

<!--en:f12bf86d-->
| **Nesterov 超前加速** | $\mathbf{v}_{k+1} = \beta\mathbf{v}_k - \frac{1}{L}\nabla f(\mathbf{x}_k + \beta\mathbf{v}_k)$ | $\rho_{\mathrm{NAG}} = 1 - \frac{1}{\sqrt{\kappa}}$（$\mu=0$ 时为 $O(1/k^2)$） | 在非二次目标上也全局达到最优的 $O(\sqrt{\kappa})$ |
