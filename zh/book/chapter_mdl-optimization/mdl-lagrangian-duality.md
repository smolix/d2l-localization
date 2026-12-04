<!--en:572c847e-->
# 对偶性

<!--en:e7119089-->
当迭代求解器停止取得进展并报告收敛时，一个自然的问题依然存在：它返回的点究竟是不是最优的？对于无约束凸函数，零梯度立刻就能给出答案（:numref:`sec_mdl-convexity`）。然而一旦存在约束，最优点通常落在边界上且梯度非零（:numref:`sec_mdl-constrained-optimization-duality`），于是这条简单检验便不再适用。因此，数值求解器与数学证明都需要另一种工具：最优值的可靠下界。本节将系统地建立构造这类下界的方法，并揭示 KKT 条件中的拉格朗日乘子究竟度量了什么。

<!--en:52215460-->
为了具体看清难点，让我们回到 :numref:`subsec_mdl-kkt-conditions` 的裁剪问题。在那里，我们在单位圆盘 $\|\mathbf{x}\| \le 1$ 上最小化到目标 $\mathbf{x}_0 = (3, 4)$ 的平方距离 $\tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2$，求得最优点 $\mathbf{x}^\star = (0.6, 0.8)$ 与最优值 $8$。（此处我们用 $\mathbf{x}_0$ 代替 $\mathbf{y}$，把 $\mathbf{y}$ 留给后文的标签以及凸共轭的自变量。）现在设想一台迭代求解器停在 $\mathbf{x} = (0.55, 0.835)$。该点是可行的，因为 $\|\mathbf{x}\|^2 = 0.9997 \le 1$，并且目标值为 $8.01$。我们如何判断 $8.01$ 已经接近最优，还是圆盘里另有一点能达到 $7$？真实最优点处的梯度为 $(-2.4, -3.2)$，远非为零，而圆盘包含无穷多个点，逐一检查根本不可能。

<!--en:777003f0-->
核心思路是将约束折入目标函数中。把约束函数 $\tfrac12(\|\mathbf{x}\|^2 - 1)$ 的非负倍 $\lambda \ge 0$ 加到目标上。在每个可行点处，这项附加项都非正，因此将修改后的目标在整个 $\mathbb{R}^2$ 上最小化，所得值必不超过约束最优值。于是，每个 $\lambda \ge 0$ 的选择都通过一次无约束最小化给出一个下界，而 $\lambda = 4$ 给出的下界恰好为 $8$——立刻证明求解器得到的 $8.01$ 距离最优不超过 $0.01$。寻找最紧的此类下界定义了一个伴随优化问题，即*对偶问题*。令人惊叹的是，即便原问题非凸，对偶问题也始终是凸的。对于存在严格可行点的凸问题，其对偶最优值与约束最优值完全相等，且最优乘子告诉我们当每条约束放松时，最优值会以多快的速度改善。

<!--en:5ccb2b35-->
接下来，我们首先用这一构造下界的思路证明裁剪问题的最优性并陈述*弱对偶性*——一条适用于任何优化问题的两行论证。随后我们为凸问题建立*强对偶性*（其证明包含本节唯一精妙的几何步骤），并将最优乘子解释为*影子价格*，从而把权重衰减与范数约束直接联系起来。在引入*凸共轭*作为计算线性约束问题对偶的便捷工具（初次阅读时可略读）之后，我们将剖析三个极具启发性的例子：支持向量机、注水功率分配，以及一个最优对偶下界严格低于最优值的非凸问题。所有计算规模都足够小，用 NumPy 即可完成，绘图则由 `d2l` 处理。

<!--en:40c031e5-->
## 对偶问题

<!--en:e47938fc-->
我们的首要目标是在不逐一检查可行点的前提下，证明裁剪问题没有任何可行点能达到低于 $8$ 的目标值。本节的每一条下界都建立在一条极其初等的观察之上：在任意可行点处，每条不等式约束函数均非正。

<!--en:67511456-->
### 由单个乘子构造下界

<!--en:57d90043-->
回顾裁剪问题：最小化 $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2$（其中 $\mathbf{x}_0 = (3, 4)$），受约束于 $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) \le 0$。在 $g$ 中加入因子 $\tfrac12$ 只是为了让其梯度恰好等于 $\mathbf{x}$。由 KKT 条件我们已经知道解为 $\mathbf{x}^\star = \mathbf{x}_0 / \|\mathbf{x}_0\| = (0.6, 0.8)$，最优值为 $p^\star = \tfrac12(5 - 1)^2 = 8$，最优乘子 $\lambda^\star = 4$ 由平稳性条件 $\nabla f(\mathbf{x}^\star) + \lambda^\star \mathbf{x}^\star = (-2.4, -3.2) + 4\,(0.6, 0.8) = \mathbf{0}$ 确定。

<!--en:0bb19240-->
现在任取乘子 $\lambda \ge 0$ 与任意可行点 $\mathbf{x}$。由于 $g(\mathbf{x}) \le 0$ 且 $\lambda \ge 0$，两者的乘积 $\lambda g(\mathbf{x})$ 非正，这意味着 $f(\mathbf{x}) + \lambda g(\mathbf{x}) \le f(\mathbf{x})$。将左端在整个 $\mathbb{R}^2$ 上最小化只会使其更小，因此该无约束极小值至多为 $f(\mathbf{x})$。既然这对所有可行点 $\mathbf{x}$ 都成立，对最优可行点 $\mathbf{x}$ 自然也成立：

<!--en:12379109-->
让我们显式计算左端。被最小化的函数正是拉格朗日函数 $\mathcal{L}(\mathbf{x}, \lambda) = \tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2 + \tfrac\lambda2(\|\mathbf{x}\|^2 - 1)$。对任意 $\lambda \ge 0$，它是关于 $\mathbf{x}$ 的凸二次函数，Hessian 矩阵为 $(1 + \lambda)\mathbf{I}$，因此其唯一极小值点出现在梯度 $(\mathbf{x} - \mathbf{x}_0) + \lambda \mathbf{x}$ 为零之处：$\mathbf{x}(\lambda) = \mathbf{x}_0 / (1 + \lambda)$。增大 $\lambda$ 会把 $\mathbf{x}_0$ 更强地向原点收缩。利用 $\mathbf{x}(\lambda) - \mathbf{x}_0 = -\lambda\mathbf{x}_0 / (1 + \lambda)$ 与 $\|\mathbf{x}_0\|^2 = 25$，将 $\mathbf{x}(\lambda)$ 代回拉格朗日函数，得 $\tfrac12\|\mathbf{x}(\lambda) - \mathbf{x}_0\|^2 = \tfrac{25}{2}\lambda^2/(1+\lambda)^2$ 以及 $\tfrac\lambda2\|\mathbf{x}(\lambda)\|^2 = \tfrac{25}{2}\lambda/(1+\lambda)^2$。合并这两个分式可约去一个因子 $(1 + \lambda)$，使极小值化为关于 $\lambda$ 的简洁函数：

<!--en:8ea99047-->
这两项朝相反方向拉扯。随着 $\lambda$ 增大，第一项上升趋近 $12.5$，而来自 $g$ 中常数 $-\tfrac12$ 的第二项则线性下降趋于负无穷。最紧的下界位于这两种效应恰好平衡之处。

<!--en:bf076653-->
代入几个数值就能让这种平衡一目了然：$q(0) = 0$、$q(1) = 5.75$、$q(2) = 7.33$、$q(3) = 7.875$、$q(4) = 8$、$q(5) = 7.92$ 以及 $q(8) = 7.11$。其中每一个数值都是 $p^\star$ 的有效下界。求导得 $q'(\lambda) = \tfrac{25}{2(1 + \lambda)^2} - \tfrac12$，令其为零得 $(1 + \lambda)^2 = 25$，即 $\lambda = 4$。由于 $q''(\lambda) = -25/(1 + \lambda)^3 < 0$，$\lambda = 4$ 是唯一极大值点，取到 $q(4) = 10 - 2 = 8 = p^\star$。最紧的下界恰好等于真实最优值，而达到该下界的乘子正是 KKT 乘子。这认证了求解器的值 $8.01$ 距离最优不超过 $0.01$；即便未经优化的猜测如 $\lambda = 3$，也已经足以认证其距最优不超过 $0.135$。

<!--en:f09aa88d-->
为什么恰好在 $\lambda = 4$ 处击中了最优值？考察拉格朗日极小值点处的约束值：$g(\mathbf{x}(\lambda)) = \tfrac12\bigl(25/(1 + \lambda)^2 - 1\bigr)$。当 $\lambda < 4$ 时，乘子太弱，不足以将极小值点拉入单位圆盘内（例如 $\mathbf{x}(1) = (1.5, 2)$ 的范数为 $2.5$），因此 $g(\mathbf{x}(\lambda)) > 0$，所得下界反映的是一个不可行点。当 $\lambda > 4$ 时，乘子将极小值点拉得过于深入内部（例如 $\mathbf{x}(8)$ 的范数为 $\tfrac59$），使得 $\lambda g(\mathbf{x}(\lambda)) < 0$ 将下界重新拉低。恰好在 $\lambda = 4$ 处，极小值点 $\mathbf{x}(4) = (0.6, 0.8)$ 落在边界圆周上，惩罚项 $\lambda g(\mathbf{x}(\lambda))$ 归零，下界与一个可行点的目标值完全重合。

<!--en:ff322069-->
让我们在一组 $\lambda$ 网格点上将 $q(\lambda)$ 与 $p^\star$ 并排绘制，观察这些下界的形态。

<!--en:820973a4-->
所得曲线是凹函数，处处位于水平线 $p^\star = 8$ 下方，并在 $\lambda = 4$ 处与之相切一次。令人意外的是，这里的凹性与圆盘的几何毫无关系：正如我们下面要证明的，对*任意*优化问题，对偶函数都是凹函数。

<!--en:0f078303-->
### 拉格朗日对偶函数

<!--en:dc07b7a5-->
上述下界论证完全不依赖于裁剪问题。让我们把同一构造应用到 :numref:`subsec_mdl-kkt-conditions` 的一般约束问题上：

<!--en:8fc1451c-->
其最优值记作 $p^\star$，定义为 $f$ 在所有可行点上的下确界（若不存在可行点则 $p^\star = +\infty$）。这里 $\mathcal{D}$ 是 $f$ 及所有约束函数的公共定义域；除非我们把某个集合保留为硬约束（如同本节末尾对偶间隙例子中的 $[0, 1]$），它通常就是 $\mathbb{R}^n$。拉格朗日函数为每条约束引入一个乘子：

<!--en:593d2a74-->
其中不等式乘子满足 $\lambda_i \ge 0$，等式乘子 $\nu_j \in \mathbb{R}$ 符号不受限制。我们用 $\boldsymbol{\lambda} \succeq 0$ 表示每个坐标 $i$ 均满足 $\lambda_i \ge 0$。

<!--en:d1c47070-->
固定乘子并对 $\mathbf{x}$ 最小化拉格朗日函数，就把下界构造转化为 $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 的函数。**拉格朗日对偶函数**定义为

<!--en:49672262-->
换句话说，$q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 问的是：一旦去掉硬约束并代之以按 $\boldsymbol{\lambda}$ 和 $\boldsymbol{\nu}$ 加权的线性惩罚，$f$ 最低能降到多少。对裁剪问题，这给出 :eqref:`eq_mdl-opt-ball-dual`。一般而言，下确界不必可达，甚至可能等于 $-\infty$。例如，假设在 $-x \le 0$ 约束下最小化 $x$：拉格朗日函数 $(1 - \lambda)x$ 除非 $\lambda = 1$ 否则无下界，因而 $q(1) = 0$，其余 $\lambda$ 处皆为 $q(\lambda) = -\infty$。$-\infty$ 这个下界虽然平凡成立却毫无用处。使 $q(\boldsymbol{\lambda}, \boldsymbol{\nu}) > -\infty$ 的乘子集合称为 $q$ 的*有效定义域*；后文推导支持向量机对偶时，这条隐式定义域限制将浮现为一条显式等式约束。

<!--en:1eca180d-->
无需对 $f$、$g_i$ 或 $h_j$ 做任何假设——甚至不需要凸性或可微性——$q$ 就满足两条基本性质。

<!--en:f61675fa-->
**命题（对偶函数是凹函数）**。*对于任意原始问题，:eqref:`eq_mdl-opt-dual-function` 中的 $q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 均为凹函数。*

<!--en:a6b2ddff-->
**证明**。固定任意 $\mathbf{x} \in \mathcal{D}$。由于乘子以线性方式进入 $\mathcal{L}$，映射 $(\boldsymbol{\lambda}, \boldsymbol{\nu}) \mapsto \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})$ 是仿射函数。对偶函数 $q$ 是这族仿射函数的逐点下确界。因此其**下方图**（hypograph）——即位于其图像上及图像下方的点集——是位于各仿射函数下方的半空间之交。由于任意凸集的交集仍为凸集，因此 $q$ 是凹函数。$\blacksquare$

<!--en:b449d6fc-->
:numref:`fig_mdl-opt-dual-envelope` 为裁剪问题绘出了这一构造。每条虚线都是某个固定 $\mathbf{x}$ 的拉格朗日函数随 $\lambda$ 变化的直线，而 $q$ 则是处处位于所有虚线下方的下包络曲线。裁剪问题的目标恰好是凸的，但上述论证根本没有用到这一点：无论 $f$ 和 $g$ 的形状如何，一族直线的下包络永远是凹的。

<!--en:8dd7c903-->
![作为下包络的裁剪问题对偶函数。每个固定 $\mathbf{x}$ 贡献一条直线 $\lambda \mapsto \mathcal{L}(\mathbf{x}, \lambda)$（虚线），而 $q(\lambda)$ 是所有这些直线在 $\lambda$ 处的最低值。图中绘出的直线对应若干 $\lambda$ 值下的极小值点 $\mathbf{x}(\lambda) = \mathbf{x}_0/(1+\lambda)$，每条直线都在各自的 $\lambda$ 处与 $q$ 相切（圆点）。$\mathbf{x}^\star = \mathbf{x}(4)$ 对应的直线是水平的，因为 $g(\mathbf{x}^\star) = 0$；它在极大值 $d^\star = q(4) = p^\star = 8$ 处与 $q$ 相切。](../img/mdl-opt-dual-envelope.svg)

<!--en:4cc68c5a-->
**命题（弱对偶性）**。*若 $\mathbf{x}$ 可行且 $\boldsymbol{\lambda} \succeq 0$，则 $q(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le f(\mathbf{x})$。从而*

<!--en:480fe1c0-->
**证明**。对任意可行 $\mathbf{x}$ 和任意 $\boldsymbol{\lambda} \succeq 0$，有 $\lambda_i g_i(\mathbf{x}) \le 0$（因 $\lambda_i \ge 0$ 且 $g_i(\mathbf{x}) \le 0$）以及 $\nu_j h_j(\mathbf{x}) = 0$。因此，

<!--en:1bcd02d2-->
对左端在满足 $\boldsymbol{\lambda} \succeq 0$ 的 $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 上取上确界、对右端在可行 $\mathbf{x}$ 上取下确界，即得 :eqref:`eq_mdl-opt-weak-duality`。$\blacksquare$

<!--en:21660043-->
弱对偶性正是那条两行不等式，它把裁剪问题中的每一个 $q(\lambda)$ 都变成了经过认证的下界。它也正是 :numref:`subsec_mdl-kkt-conditions` 中 KKT 充分性背后的核心引擎——在 KKT 乘子处求值时，互补松弛性使这条不等式链中的两个不等号同时取等。

<!--en:569722bc-->
在 $\boldsymbol{\lambda} \succeq 0$ 与 $\boldsymbol{\nu}$ 上最大化 $q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 称为**对偶问题**。由于它是在凸集上最大化凹函数，对偶问题*始终*是一个凸优化问题，哪怕原始问题高度非凸也不例外。其最优值 $d^\star$ 是这一构造所能提供的最紧下界，而任意对偶可行点 $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 都给出有效下界。非负差值 $p^\star - d^\star \ge 0$ 称为**对偶间隙**。裁剪问题的对偶间隙为零，而本节最后一个案例将展示严格大于零的间隙。下一个自然的问题便是：我们何时能事先保证对偶间隙为零？

<!--en:8d7df980-->
## 强对偶性

<!--en:3c57ca05-->
在裁剪问题中，最紧的对偶下界与原始最优值完全吻合。但对非凸问题而言，对偶下界可能严格偏小，只能认证答案的一部分。幸运的是，两项温和的条件——凸性与单个严格可行点——就足以闭合对偶间隙。从可达约束值与目标值的简单几何视角，就能看出为何两者缺一不可。

<!--en:9ad8f1db-->
### Slater 条件

<!--en:ca1f9704-->
**命题（Slater 条件蕴含强对偶性）**。*设问题为凸问题（$f$ 与每个 $g_i$ 均凸，每个 $h_j$ 均仿射）且满足 Slater 条件（:numref:`subsec_mdl-constraint-qualifications`）：存在位于 $\mathcal{D}$ 相对内部的可行点 $\bar{\mathbf{x}}$，对每条非仿射不等式约束 $g_i$ 满足 $g_i(\bar{\mathbf{x}}) < 0$。则 $d^\star = p^\star$，且只要 $p^\star$ 有限，对偶最优值必可达。*

<!--en:82193ac2-->
这与 :numref:`subsec_mdl-kkt-conditions` 中为凸问题引入的约束规范完全相同：至少有一个点严格位于所有弯曲不等式约束的内部。（高维完整证明参见 :citet:`Boyd.Vandenberghe.2004` 第 5.3.2 节。）裁剪问题毫不费力地满足 Slater 条件：$f$ 与 $g$ 都是凸函数，且原点 $\mathbf{0}$ 满足 $g(\mathbf{0}) = -\tfrac12 < 0$。因此甚至在求任何导数之前，$q(4) = p^\star$ 就已得到保证。

<!--en:5b53975c-->
为了理解*为何*凸性与严格可行性能够闭合间隙，考虑仅有一条不等式约束 $g(\mathbf{x}) \le 0$ 的问题。将每个点 $\mathbf{x} \in \mathcal{D}$ 映射到其约束值与目标值组成的数对 $(g(\mathbf{x}), f(\mathbf{x}))$，并收集位于这些数对上方及右侧的所有点：

<!--en:13a2b897-->
在这个 $(u, t)$ 平面上，可行点对应 $u \le 0$，因此原始最优值 $p^\star$ 就是 $\mathcal{A}$ 在纵轴 $u = 0$ 上达到的最低高度 $t$。现在固定 $\lambda \ge 0$。在给定 $\mathbf{x}$ 所贡献的所有 $(u, t)$ 中，线性函数 $t + \lambda u$ 在 $(g(\mathbf{x}), f(\mathbf{x}))$ 处取最小值，因此 $q(\lambda) = \inf_{(u, t) \in \mathcal{A}} (t + \lambda u)$。从几何上看，我们取一条斜率为 $-\lambda$ 的直线 $t + \lambda u = c$，从下方不断向上推移直至恰好支撑 $\mathcal{A}$；它在纵轴 $u = 0$ 上的截距就是 $q(\lambda)$。由于整个集合 $\mathcal{A}$ 都位于这条支撑线的上方或其上，截距 $q(\lambda)$ 绝不可能超过 $p^\star$。这正是弱对偶性的直观图像（:numref:`fig_mdl-opt-primal-dual-gap`）。

<!--en:63c7230c-->
![对偶性的支撑线几何。每个 $\mathbf{x}$ 映射到 $(g(\mathbf{x}),f(\mathbf{x}))$；阴影集合 $\mathcal{A}$ 包含这些数对及其上方与右侧的所有点。在 $\lambda$ 处求对偶函数相当于将斜率为 $-\lambda$ 的直线向上推至从下方支撑 $\mathcal{A}$，其在 $u=0$ 处的截距即为 $q(\lambda)$。(a) 裁剪问题：$\mathcal{A}$ 为凸集且 $\mathbf{0}$ 严格可行，因此最优支撑线以斜率 $-4$ 切于 $(0,p^\star)$，给出 $d^\star=p^\star=8$。(b) 在 $[0,1]$ 上受 $x\le\tfrac12$ 约束最小化 $-x^2$：$\mathcal{A}$ 非凸，最高支撑线严格从 $(0,p^\star)$ 下方穿过，留下 $d^\star=-\tfrac12<-\tfrac14=p^\star$。](../img/mdl-opt-primal-dual-gap.svg)

<!--en:fd143e5f-->
有了这幅几何图像，单条不等式约束下强对偶性的证明便豁然开朗。

<!--en:84ceb212-->
**证明（单条不等式约束且 $g(\bar{\mathbf{x}}) < 0$，$p^\star$ 有限）**。首先，$\mathcal{A}$ 是凸集。任取 $\mathcal{A}$ 中分别由 $\mathbf{x}_1$ 和 $\mathbf{x}_2$ 贡献的两点 $(u_1, t_1)$ 与 $(u_2, t_2)$，以及任意 $\theta \in [0, 1]$。由 $g$ 的凸性，中点 $\mathbf{x}_\theta = \theta\mathbf{x}_1 + (1 - \theta)\mathbf{x}_2$ 满足 $g(\mathbf{x}_\theta) \le \theta g(\mathbf{x}_1) + (1 - \theta) g(\mathbf{x}_2) \le \theta u_1 + (1 - \theta) u_2$，对 $f$ 同理。因此 $(u_1, t_1)$ 与 $(u_2, t_2)$ 的凸组合仍属于 $\mathcal{A}$。

<!--en:1b9651b0-->
其次，$(0, p^\star)$ 位于 $\mathcal{A}$ 的边界上：它是 $\mathcal{A}$ 中点列的极限，而对任意 $\varepsilon > 0$ 有 $(0, p^\star - \varepsilon) \notin \mathcal{A}$。凸集的每个边界点都存在支撑线：存在非零向量 $(\lambda, \gamma) \neq (0, 0)$，使得对所有 $(u, t) \in \mathcal{A}$ 有 $\gamma t + \lambda u \ge \gamma p^\star$（:citet:`Boyd.Vandenberghe.2004`，第 2.5.2 节；这与 :numref:`sec_mdl-convexity` 中产生次梯度的几何事实完全相同）。由于 $\mathcal{A}$ 向上和向右无限延伸，必有 $\gamma \ge 0$ 与 $\lambda \ge 0$。

<!--en:c053643c-->
能否有 $\gamma = 0$？若如此，则支撑线竖直且 $\lambda > 0$，迫使整个 $\mathcal{A}$ 上都满足 $\lambda u \ge 0$（从而 $u \ge 0$）。这与严格可行点 $\bar{\mathbf{x}}$ 矛盾，因为它贡献了 $u = g(\bar{\mathbf{x}}) < 0$。因此必有 $\gamma > 0$。两边除以 $\gamma$ 得对所有 $(u, t) \in \mathcal{A}$ 有 $t + (\lambda/\gamma)\,u \ge p^\star$，即 $q(\lambda/\gamma) \ge p^\star$。结合弱对偶性，得 $q(\lambda/\gamma) = p^\star$：对偶最优值可达且等于 $p^\star$。$\blacksquare$

<!--en:50f6400b-->
留意两条假设在证明中如何泾渭分明地各司其职。凸性只用了一次，用于保证 $\mathcal{A}$ 为凸集，从而在 $(0, p^\star)$ 处存在支撑线。Slater 条件也只用了一次，用于防止该支撑线竖直（那将对应无穷大乘子）。在 :numref:`fig_mdl-opt-primal-dual-gap` 的图 (a) 中，对裁剪问题而言，范数为 $\|\mathbf{x}\| = r$ 的点具有最小目标值 $\tfrac12(5 - r)^2$ 与约束值 $u = \tfrac12(r^2 - 1)$，因此 $\mathcal{A}$ 的下边界是曲线 $t = \tfrac12\bigl(5 - \sqrt{1 + 2u}\bigr)^2$。它在 $u = 0$ 处的斜率为 $-4$，恰好匹配斜率为 $-\lambda^\star = -4$ 的最优支撑线。图 (b) 预告了本节末尾的非凸示例：在那里 $\mathcal{A}$ 朝错误方向弯曲，使得每条位于 $\mathcal{A}$ 下方的直线都严格从 $(0, p^\star)$ 下方穿过。

<!--en:fc55be48-->
### 鞍点

<!--en:5d43e006-->
强对偶性也可以纯粹用拉格朗日函数重新表述，甚至不必提及对偶函数。注意到我们可以把原始问题改写为极小–极大问题：对任意 $\mathbf{x} \in \mathcal{D}$，

<!--en:66d24b5c-->
若 $\mathbf{x}$ 违反任意约束，我们便可放大对应乘子将 $\mathcal{L}$ 推向 $+\infty$；若 $\mathbf{x}$ 可行，乘子所能做的最好选择便是在每条松弛约束上取 $\lambda_i = 0$，留下 $f(\mathbf{x})$。由此可得 $p^\star = \inf_{\mathbf{x}} \sup_{\boldsymbol{\lambda} \succeq 0, \boldsymbol{\nu}} \mathcal{L}$，而按定义有 $d^\star = \sup_{\boldsymbol{\lambda} \succeq 0, \boldsymbol{\nu}} \inf_{\mathbf{x}} \mathcal{L}$。弱对偶性不过是适用于任意二元函数的普适不等式 $\sup \inf \le \inf \sup$。强对偶性则表明，我们可以交换极小化与极大化的次序而不改变结果。当两个最优值均可达时，这种可交换性等价于拉格朗日函数存在鞍点。

<!--en:165d5173-->
**命题（强对偶性即鞍点）**。*设强对偶性成立，且原始最优值在 $\mathbf{x}^\star$ 处、对偶最优值在 $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 处均可达。则 $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 是拉格朗日函数的* **鞍点**：*对所有 $\mathbf{x} \in \mathcal{D}$、所有 $\boldsymbol{\lambda} \succeq 0$ 与所有 $\boldsymbol{\nu}$，有*

<!--en:37ec584e-->
*反之，$\mathcal{L}$ 在 $\mathbf{x} \in \mathcal{D}$ 与 $(\boldsymbol{\lambda} \succeq 0, \boldsymbol{\nu})$ 上的任意鞍点都会闭合对偶间隙，且鞍点值为 $p^\star = d^\star$。*

<!--en:b00567e3-->
**证明**。由 $q$ 的定义及弱对偶性，

<!--en:c316cfea-->
其中最后一个不等号成立是因为 $\lambda_i^\star \ge 0$ 与 $g_i(\mathbf{x}^\star) \le 0$ 使每项惩罚非正。强对偶性（$d^\star = p^\star$）迫使该不等式链中的每个不等号都取等。左端取等意味着 $\mathbf{x}^\star$ 最小化 $\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$，给出 :eqref:`eq_mdl-opt-saddle-point` 的右半边不等式。右端取等迫使 $\sum_i \lambda_i^\star g_i(\mathbf{x}^\star) = 0$，即互补松弛性。因此对任意 $\boldsymbol{\lambda} \succeq 0$ 与 $\boldsymbol{\nu}$，有 $\mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}, \boldsymbol{\nu}) = f(\mathbf{x}^\star) + \sum_i \lambda_i g_i(\mathbf{x}^\star) \le f(\mathbf{x}^\star) = \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$，给出 :eqref:`eq_mdl-opt-saddle-point` 的左半边不等式。

<!--en:22beb46f-->
反之，若 $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 是鞍点，则

<!--en:8b6455d8-->
这表明 $p^\star \le d^\star$。弱对偶性提供反向不等式，因此 $p^\star = d^\star$。$\blacksquare$

<!--en:6b69060b-->
在裁剪示例中，鞍点为 $(\mathbf{x}^\star, \lambda^\star) = ((0.6, 0.8), 4)$：使 $\mathbf{x}$ 偏离 $\mathbf{x}^\star$ 会增大 $\mathcal{L}(\cdot, 4)$，而改变 $\lambda$ 时由于 $g(\mathbf{x}^\star) = 0$，$\mathcal{L}(\mathbf{x}^\star, \lambda) = 8$ 保持平坦。

<!--en:ec0ee7dc-->
强对偶性带来三项实际益处：

<!--en:a38b5087-->
- *对偶问题可能比原始问题更简单或维度更低*。支持向量机的对偶问题每个数据点仅对应一个变量，只带简单的符号约束和至多一条等式约束；练习 :exref:`ex_mdl-lagrangian-duality-ridge-dual` 中的岭回归对偶则归结为一个规模等于样本数而非特征维度的线性方程组。

<!--en:ea7c6fd1-->
- *每个对偶点都提供停止准则*。对任意原始可行 $\mathbf{x}$ 与任意对偶可行 $(\boldsymbol{\lambda}, \boldsymbol{\nu})$，间隙 $f(\mathbf{x}) - q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 给出 $f(\mathbf{x})$ 距 $p^\star$ 的上界。

<!--en:a84c9e43-->
- *对偶解有助于恢复原始解*。由 :eqref:`eq_mdl-opt-saddle-point`，$\mathbf{x}^\star$ 位于 $\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 的极小值点*之中*。当该极小值点唯一时（例如当 $f$ 严格凸时），它立即给出 $\mathbf{x}^\star$，正如裁剪问题中的 $\mathbf{x}(4) = \mathbf{x}_0 / 5 = \mathbf{x}^\star$。当极小值点不唯一时，可行性与互补松弛性会从极小值点集合中挑出 $\mathbf{x}^\star$。在线性规划中，$\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star)$ 关于 $\mathbf{x}$ 是平坦的；在下文带未惩罚偏置项的 SVM 中，最小化拉格朗日函数会留下未定的偏置项，而互补松弛性将其唯一确定。

<!--en:a4c21721-->
鞍点命题也确立了 KKT 条件的必要性——:numref:`subsec_mdl-kkt-conditions` 已对凸问题证明了其充分性。设定义在 $\mathcal{D} = \mathbb{R}^n$ 上、具有可微 $f$、$g_i$ 和 $h_j$ 的凸问题满足 Slater 条件，并在 $\mathbf{x}^\star$ 处取到最优值。则强对偶性成立且存在可达的对偶最优解 $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$。由于 $\mathbf{x}^\star$ 在整个 $\mathbb{R}^n$ 上最小化 $\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$，其梯度 $\nabla_{\mathbf{x}} \mathcal{L}$ 在该处为零，并且如前所述互补松弛性同样成立。结合原始与对偶可行性，这正是全部四条 KKT 条件：在 Slater 条件下，它们既必要又充分。

<!--en:d4685887-->
最后，即便在没有显式约束的深度学习问题中，极小–极大结构也随处可见。生成对抗网络（:numref:`sec_basic_gan`）与对抗训练都直接表述为 $\min_{\boldsymbol{\theta}} \max_{\boldsymbol{\phi}}$ 博弈 :cite:`Goodfellow.Pouget-Abadie.Mirza.ea.2014,Madry.Makelov.Schmidt.ea.2018`。若不存在鞍点，其 $\min\max$ 值与 $\max\min$ 值之间可能存在间隙。即便鞍点确实存在，对极小化变量执行梯度下降的同时对极大化变量执行梯度上升，也可能无法收敛：对于以原点为鞍点的简单双线性目标 $xy$，同步下降–上升对任意正步长都会向外螺旋发散（练习 :exref:`ex_mdl-lagrangian-duality-descent-ascent`）。

<!--en:d3317854-->
## 作为价格的乘子

<!--en:235d3159-->
一条约束值多少钱？在裁剪问题中，如果我们稍微放大单位圆盘，能离 $\mathbf{x}_0$ 更近多少？最优拉格朗日乘子直接回答了这个问题。更妙的是，同样的灵敏度论证揭示：对于凸损失，权重衰减与对权重施加范数约束所刻画出的解族完全相同。

<!--en:1ef82dda-->
### 影子价格

<!--en:97163e32-->
为了度量每条约束的价值，我们扰动其右端项，并追踪最优目标值的变化。对于扰动向量 $\mathbf{u} \in \mathbb{R}^m$ 与 $\mathbf{v} \in \mathbb{R}^p$，定义扰动最优值

<!--en:bf4ceac2-->
在 $(\mathbf{0}, \mathbf{0})$ 处我们恢复原始最优值 $p^\star(\mathbf{0}, \mathbf{0})$，而取 $u_i > 0$ 则放松了第 $i$ 条不等式约束。我们在几何上已经见过这个函数：对于单条不等式约束，$p^\star(u)$ 正是 :numref:`fig_mdl-opt-primal-dual-gap` 中集合 $\mathcal{A}$ 在横坐标 $u$ 处达到的最低高度 $t$。$\mathcal{A}$ 的下边界就是 $p^\star(u)$ 的图像，而斜率为 $-\lambda^\star$ 的支撑线处处位于其下方。下一个命题将该几何不等式推广到任意数量的约束。

<!--en:c38c6829-->
**命题（乘子即影子价格）**。*设强对偶性成立且对偶最优解为 $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$。则对所有 $\mathbf{u}$ 和 $\mathbf{v}$，有*

<!--en:84e66b9f-->
*且若 $p^\star$ 在 $(\mathbf{0}, \mathbf{0})$ 处可微，则在该处有 $\nabla_{\mathbf{u}} p^\star = -\boldsymbol{\lambda}^\star$ 与 $\nabla_{\mathbf{v}} p^\star = -\boldsymbol{\nu}^\star$。*

<!--en:278a6978-->
**证明**。设 $\mathbf{x}$ 为扰动问题的任意可行点，即 $g_i(\mathbf{x}) \le u_i$ 且 $h_j(\mathbf{x}) = v_j$。利用强对偶性、$q$ 作为下确界的定义、$\lambda_i^\star \ge 0$ 以及扰动约束，我们得到

<!--en:c4a5b3e5-->
对所有扰动可行点 $\mathbf{x}$ 取下确界即得 :eqref:`eq_mdl-opt-shadow-price`。若 $p^\star$ 在原点可微，则非负函数 $p^\star(\mathbf{u}, \mathbf{v}) - p^\star(\mathbf{0}, \mathbf{0}) + \boldsymbol{\lambda}^{\star\top}\mathbf{u} + \boldsymbol{\nu}^{\star\top}\mathbf{v}$ 在 $(\mathbf{0}, \mathbf{0})$ 处取到全局极小值 $0$，因而其梯度在该处必为零。$\blacksquare$

<!--en:1ef9ea18-->
最优乘子 $\lambda_i^\star$ 称为第 $i$ 条约束的**影子价格**（shadow price）：它度量了约束放松时最优值改善的速率。注意 :eqref:`eq_mdl-opt-shadow-price` 是全局成立的，适用于*任意*大小的扰动。将第 $i$ 条约束放松 $u_i > 0$ 至多只能将最优值降低 $\lambda_i^\star u_i$，而将其收紧同样幅度则至少会使最优值升高 $\lambda_i^\star u_i$；当 $p^\star$ 可微时，一阶变化量恰好为 $-\lambda_i^\star u_i$。由互补松弛性，松弛约束满足 $\lambda_i^\star = 0$，这与直觉吻合：放松一条本未起紧约束作用的限制无法改善最优值。

<!--en:92c79868-->
让我们在裁剪问题上检验这一结论。将 $g(\mathbf{x}) \le 0$ 放松为 $g(\mathbf{x}) \le u$ 会把圆盘扩大到半径 $r = \sqrt{1 + 2u}$，给出 $p^\star(u) = \tfrac12\bigl(5 - \sqrt{1 + 2u}\bigr)^2$——即我们先前算出的 $\mathcal{A}$ 的下边界——它在 $u = 0$ 处的导数确实为 $-4 = -\lambda^\star$。若将约束放松 $u = \tfrac12$（圆盘半径变为 $\sqrt2$），新的最优值为 $p^\star(\tfrac12) = \tfrac12(5 - \sqrt2)^2 \approx 6.43$，稳稳高于 :eqref:`eq_mdl-opt-shadow-price` 所保证的全局下界 $8 - 4 \cdot \tfrac12 = 6$。

<!--en:b2f67a97-->
有一个细节值得留意：乘子取决于约束的缩放方式。这里的 $\lambda^\star = 4$ 给 $u$ 定价，它相当于平方半径的*一半*，并非半径 $r$ 本身。按单位半径计，链式法则给出 $\mathrm{d}p^\star / \mathrm{d}r = -(5 - r)$，它等于 $r$ 乘以对 $u$ 的导数，仅因 $r = 1$ 才恰好等于 $-\lambda^\star$。缩放约束会相应缩放其乘子：若把约束写作不含因子 $\tfrac12$ 的 $\|\mathbf{x}\|^2 - 1 \le 0$，乘子就会减半为 $2$。

<!--en:3a522141-->
:numref:`subsec_mdl-closest-point` 中的最近点问题展示了等式情形。那里 $\tfrac12\|\mathbf{x}\|^2$ 在超平面 $\mathbf{a}^\top\mathbf{x} = b$ 上的极小值为 $p^\star(b) = b^2 / (2\|\mathbf{a}\|^2)$，而 $\partial p^\star / \partial b = -\nu^\star$ 正是将 :eqref:`eq_mdl-opt-shadow-price` 应用于扰动 $h(\mathbf{x}) = \mathbf{a}^\top\mathbf{x} - b = v$（将超平面平移到 $b + v$）的结果。这解释了我们在那一节中数值观测到的 $0.02 = 0.2 \cdot 0.1$ 的增量。

<!--en:cb335928-->
### 权重衰减与范数约束

<!--en:7c9c65b7-->
在深度学习中，我们经常通过向训练损失 $\ell(\mathbf{w})$ 添加权重衰减（:numref:`sec_weight_decay`）或对权重施加硬范数约束来控制模型复杂度。按照本书的记号约定，这两个问题分别是

<!--en:4688b0a2-->
在惩罚问题的平稳点处，有 $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$。对于约束问题，为 $g(\mathbf{w}) = \tfrac12\|\mathbf{w}\|^2 - \tfrac12 r^2$ 引入乘子 $\lambda \ge 0$ 后，KKT 平稳性条件同样为 $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$：完全相同的方程，其中权重衰减系数扮演着拉格朗日乘子的角色。

<!--en:450b5476-->
当损失 $\ell$ 为*凸函数*时，这种等价性在两个方向上都成立。从惩罚到约束：设 $\mathbf{w}_\lambda$ 最小化惩罚目标，并取范数预算 $r = \|\mathbf{w}_\lambda\|$。此时 $\mathbf{w}_\lambda$ 可行，约束活跃（满足互补松弛性），且 KKT 平稳性自动成立。由于凸问题中 KKT 条件是充分的（:numref:`subsec_mdl-kkt-conditions`），$\mathbf{w}_\lambda$ 恰好求解该约束问题。

<!--en:bce1c70c-->
从约束到惩罚：任取预算 $r > 0$。原点 $\mathbf{w} = \mathbf{0}$ 严格可行，因此 Slater 条件成立。若约束极小值在 $\mathbf{w}^\star$ 处达到，KKT 必要性给出乘子 $\lambda^\star(r) \ge 0$，且 $\mathbf{w}^\star$ 最小化凸惩罚目标 $\ell(\mathbf{w}) + \tfrac{\lambda^\star}{2}\|\mathbf{w}\|^2$。只要 $\lambda^\star > 0$，二次项就使该目标严格凸，因而 $\mathbf{w}^\star$ 是其唯一极小值点；当预算有富余时，$\lambda^\star = 0$，惩罚问题退化为无正则化最小化。由影子价格命题可知，$\lambda^\star(r) = -\partial p^\star / \partial(\tfrac12 r^2)$：权重衰减系数正是每增加单位半平方范数所能换来的训练损失边际降幅。

<!--en:325d14fc-->
事实上，两个方向都不特定依赖于 $\ell_2$ 范数。将 $\tfrac12\|\mathbf{w}\|^2$ 替换为任意凸惩罚 $\Omega(\mathbf{w})$，例如 lasso 中使用的 $\ell_1$ 范数 $\|\mathbf{w}\|_1$（:numref:`subsec_mdl-proximal-operators`）。$\ell + \lambda\Omega$ 的任意极小值点 $\mathbf{w}_\lambda$ 都求解预算为 $\Omega(\mathbf{w}) \le \Omega(\mathbf{w}_\lambda)$ 的约束问题，因为满足该预算的每个 $\mathbf{w}$ 都有 $\ell(\mathbf{w}) \ge \ell(\mathbf{w}_\lambda) + \lambda\,(\Omega(\mathbf{w}_\lambda) - \Omega(\mathbf{w})) \ge \ell(\mathbf{w}_\lambda)$。反之，对于凸损失 $\ell$ 与严格大于 $\inf \Omega$ 的任意预算，Slater 条件成立，鞍点命题保证任何约束极小值点同样最小化 $\ell + \lambda^\star\Omega$。

<!--en:b0e393c0-->
然而，要实现完全等价，$\ell$ 的凸性必不可少。对于非凸损失，惩罚问题的平稳点仍然是对应约束问题的 KKT 点，但两者的全局解集可能不同，某些范数预算甚至无法由*任何*惩罚权重 $\lambda$ 达到（练习 :exref:`ex_mdl-lagrangian-duality-penalty-nonconvex`）。

<!--en:96d1aa2c-->
同一二次项还有第三种解释值得一提。对于噪声方差为 $\sigma^2$ 的平方损失以及权重上的各向同性高斯先验 $\mathcal{N}(\mathbf{0}, \tau^2\mathbf{I})$，取 $\lambda = \sigma^2/\tau^2$ 时的惩罚项 $\tfrac\lambda2\|\mathbf{w}\|^2$ 除去常数与整体缩放外正是负对数先验（:numref:`sec_mdl-maximum_likelihood`）。因此，同一个数 $\lambda$ 可以有三种读法：权重衰减系数、范数预算的拉格朗日乘子，以及噪声方差与先验方差之比。

<!--en:16d30b1e-->
让我们在数值上验证这一等价性。对于随机数据上的凸最小二乘损失 $\ell(\mathbf{w}) = \tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|^2$，我们通过 $(\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I})\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ 闭式求解惩罚问题，设 $r = \|\mathbf{w}_\lambda\|$，然后以步长 $1/\lambda_{\max}(\mathbf{A}^\top\mathbf{A})$ 运行投影梯度下降（通过裁剪投影到 $r$-球上）求解约束问题。约束求解器是否恢复了相同的权重？从平稳性条件出发——将 $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$ 与 $\mathbf{w}$ 做内积得 $\lambda = -\mathbf{w}^\top\nabla\ell(\mathbf{w}) / r^2$——所算出的乘子是否与 $\lambda$ 吻合？

<!--en:ba5f24c4-->
在每一行中，约束解与惩罚解都在机器精度内一致，从平稳性恢复的乘子在全部六位打印小数上与 $\lambda$ 完全吻合（具体预算 $r$ 随随机抽样而变）。惩罚与约束不过是同一条解路径的两种参数化方式，而拉格朗日乘子在两者之间起着翻译桥梁的作用。

<!--en:1a6399a9-->
## 凸共轭

<!--en:483b3ac5-->
计算对偶函数 $q$ 通常需要为每组乘子重新求解一次无约束最小化。但当约束为线性时，我们可以把公共工作提取出来，一劳永逸地完成最小化。对于约束 $\mathbf{A}\mathbf{x} \preceq \mathbf{b}$，拉格朗日函数为 $f(\mathbf{x}) + \boldsymbol{\lambda}^\top(\mathbf{A}\mathbf{x} - \mathbf{b})$，因此

<!--en:a119b51f-->
注意该下确界只依赖于 $f$ 以及单个向量 $\mathbf{A}^\top\boldsymbol{\lambda}$，而并不分别依赖于 $\mathbf{A}$ 或 $\mathbf{b}$。如果我们对每个常见目标函数 $f$ 预先一次性算出 $\inf_{\mathbf{x}} [f(\mathbf{x}) - \mathbf{y}^\top\mathbf{x}]$ 关于 $\mathbf{y}$ 的函数，那么*任何*以 $f$ 为目标的线性约束问题的对偶都可以直接查表读出。这张查找表正是凸共轭。

<!--en:9e0ca218-->
### 支撑直线

<!--en:7ffc00d6-->
先从一维函数 $f(x) = \tfrac12 x^2$ 出发，选取斜率 $y = 2$。哪些斜率为 $2$ 的直线 $t = 2x + c$ 处处位于抛物线下方或其上？我们需要对所有 $x$ 有 $2x + c \le \tfrac12 x^2$，即 $c \le \min_x (\tfrac12 x^2 - 2x) = -2$，在 $x = 2$ 处取到。最高的一条此类直线 $t = 2x - 2$ 在 $(2, 2)$ 处与抛物线相切，此处 $f'(2) = 2$。将一条斜率为 $2$ 的直线不断向下平移直至触及图像，其纵截距落在 $-2$，而数值 $\max_x (2x - \tfrac12 x^2) = 2$ 正是该截距的相反数，如 :numref:`fig_mdl-opt-conjugate-intercept`(a) 所示。

<!--en:f906f08d-->
![作为支撑直线的凸共轭。(a) 对于 $f(x)=\tfrac12x^2$ 与斜率 $2$，将斜率为 $2$ 的虚线向下平移直至触及图像，落在 $x=2$ 处，截距为 $-2$，给出 $f^*(2)=2$。(b) 对于 $f(x)=|x|$，斜率为 $\tfrac12$ 的直线在原点处支撑图像且截距为 $0$，而斜率为 $2$ 的直线无论截距多低都比 $|x|$ 增长更快，给出 $f^*(\tfrac12)=0$ 与 $f^*(2)=+\infty$。因此共轭恰好在允许图像下方存在支撑直线的斜率处取有限值。](../img/mdl-opt-conjugate-intercept.svg)

<!--en:4d2a6fe7-->
函数 $f : \mathbb{R}^n \to \mathbb{R} \cup \{+\infty\}$ 的**凸共轭**（又称 Fenchel–Legendre 变换）记录了每个斜率向量 $\mathbf{y}$ 对应的截距相反数（我们用星号 $*$ 表示共轭，用五角星 $\star$ 表示最优值）：

<!--en:ff5caa31-->
从几何上看，$f^*(\mathbf{y})$ 是处处位于 $f$ 图像下方的最高斜率 $\mathbf{y}$ 仿射函数的负纵截距。共轭不再用逐点取值来描述 $f$，而是用其支撑直线族来描述 $f$。对 $f(x) = \tfrac12 x^2$ 与任意斜率 $y$，上确界在 $x = y$ 处取到，给出 $f^*(y) = \tfrac12 y^2$：该二次函数是自身的共轭。

<!--en:a533e28a-->
允许 $f$ 取值 $+\infty$ 是编码受限定义域的便捷手法：凡是 $f(\mathbf{x}) = +\infty$ 的点都不会对上确界产生贡献，而这类广义实值函数的凸性就是其上方图的凸性。

<!--en:2b703676-->
上确界本身也可能等于 $+\infty$。取 $f(x) = |x|$ 与斜率 $y = 2$。对 $x > 0$，$2x - |x| = x$ 无界增长：无论截距多低，斜率为 $2$ 的直线都无法始终留在 V 形图像下方。反之，只要 $|y| \le 1$，就有 $yx - |x| \le 0$ 并在 $x = 0$ 处取等，因此过原点且斜率为 $y$ 的直线支撑该图像。由此当 $|y| \le 1$ 时 $f^*(y) = 0$，否则 $f^*(y) = +\infty$（:numref:`fig_mdl-opt-conjugate-intercept`(b)）。换言之，绝对值函数的共轭是区间 $[-1, 1]$ 的*指示函数*——在集合内取 $0$，在集合外取 $+\infty$。

<!--en:a5ea470b-->
由 :eqref:`eq_mdl-opt-conjugate` 立即推出两条性质。第一，无论 $f$ 是否为凸函数，$f^*$ *始终*是凸函数。对每个固定 $\mathbf{x}$，表达式 $\mathbf{y}^\top\mathbf{x} - f(\mathbf{x})$ 关于 $\mathbf{y}$ 仿射，而仿射函数的逐点上确界是凸函数，因为其上方图是位于这些仿射函数上方的半空间之交（与证明 $q$ 为凹函数的论证互为镜像）。

<!--en:f61859de-->
第二，由于 $f^*(\mathbf{y})$ 是对所有 $\mathbf{x}$ 取上确界，对每个 $\mathbf{x}$ 和 $\mathbf{y}$ 都有 $f^*(\mathbf{y}) \ge \mathbf{y}^\top\mathbf{x} - f(\mathbf{x})$。整理即得 **Fenchel–Young 不等式**：

<!--en:42eae714-->
等号成立当且仅当 $\mathbf{x}$ 达到 :eqref:`eq_mdl-opt-conjugate` 中的上确界。当 $f$ 凸且可微时，这恰好发生在 $\mathbf{y} = \nabla f(\mathbf{x})$ 处，因为此时 $\mathbf{x} \mapsto \mathbf{y}^\top\mathbf{x} - f(\mathbf{x})$ 是凹函数并在梯度为零处取极大值。凸性在此至关重要：非凸双阱函数 $\phi_0(x) = (x^2 - 1)^2$ 满足 $\phi_0'(0) = 0$，但 $\phi_0^*(0) = -\min \phi_0 = 0$ 且 $\phi_0(0) + \phi_0^*(0) = 1 > 0$，因为 $x = 0$ 是局部极大值而非水平线从下方支撑图像的点。对于自共轭对 $\tfrac12\|\mathbf{x}\|^2$，Fenchel–Young 不等式退化为熟悉的不等式 $\mathbf{y}^\top\mathbf{x} \le \tfrac12\|\mathbf{x}\|^2 + \tfrac12\|\mathbf{y}\|^2$。

<!--en:acbc5454-->
转向共轭会丢失信息吗？对于任何*恰当*（从不取 $-\infty$ 且不恒为 $+\infty$）且*闭*（上方图为闭集）的凸函数 $f$，其支撑直线完全确定了图像，再取一次共轭便恢复 $f$：$f^{**} = f$ :cite:`Rockafellar.1970`。当 $f$ 非凸（且至少被某条仿射函数从下方界住）时，$f^{**}$ 是位于 $f$ 下方的最紧闭凸函数——即其凸包络（练习 :exref:`ex_mdl-convexity-conjugate-pairs`d）。

<!--en:95b3ffb0-->
以下是本节及练习中用到的四组共轭对：

<!--en:b2bb5740-->
- $\tfrac12\|\mathbf{x}\|^2$ 与 $\tfrac12\|\mathbf{y}\|^2$，即自共轭对；

<!--en:81105514-->
- 当 $\mathbf{A} \succ 0$ 时，$\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 与 $\tfrac12\mathbf{y}^\top\mathbf{A}^{-1}\mathbf{y}$（在 $\mathbf{x} = \mathbf{A}^{-1}\mathbf{y}$ 处取到）；

<!--en:157c6b6b-->
- $e^x$ 与 $y \log y - y$（$y > 0$），在 $y = 0$ 处取 $0$、在 $y < 0$ 处取 $+\infty$（在 $x = \log y$ 处取到，因此例如 $f^*(1) = -1$ 且 $f^*(e) = 0$）；

<!--en:9df6acd0-->
- $\lambda\|\mathbf{x}\|_1$ 与盒 $\{\mathbf{y} : \|\mathbf{y}\|_\infty \le \lambda\}$ 的指示函数，即上述绝对值共轭的向量版本。

<!--en:59df5aa5-->
### 线性约束问题的对偶

<!--en:5a8221ce-->
现在回到引出共轭的线性约束问题：在 $\mathbf{A}\mathbf{x} \preceq \mathbf{b}$ 下最小化 $f(\mathbf{x})$。从下确界中提出负号，即可直接化为定义 $f^*$ 的上确界：

<!--en:4184aaa8-->
对于等式约束 $\mathbf{A}\mathbf{x} = \mathbf{b}$，完全相同的三行推导给出 $q(\boldsymbol{\nu}) = -f^*(-\mathbf{A}^\top\boldsymbol{\nu}) - \mathbf{b}^\top\boldsymbol{\nu}$，其中 $\boldsymbol{\nu}$ 符号不受限制。注意这为 $q$ 为何是凹函数提供了第二种解释：$f^*$ 为凸函数，其自变量关于 $\boldsymbol{\lambda}$ 线性，而负号将凸性翻转为凹性。

<!--en:b2742340-->
让我们在最简单的例子上试用 :eqref:`eq_mdl-opt-dual-conjugate`：求半平面中距原点最近的点，即 $\min_{\mathbf{x}} \tfrac12\|\mathbf{x}\|^2$，受约束于 $\mathbf{a}^\top\mathbf{x} \le b$，其中 $\mathbf{a} = (1, 2)$ 且 $b = -1$。由于原点违反约束（$\mathbf{a}^\top\mathbf{0} = 0 > -1$），约束在最优点处必然取紧。将 $f^*(\mathbf{y}) = \tfrac12\|\mathbf{y}\|^2$ 与 $\|\mathbf{a}\|^2 = 5$ 代入 :eqref:`eq_mdl-opt-dual-conjugate`，一步即得对偶函数：

<!--en:53adc8f5-->
令 $q'(\lambda) = 1 - 5\lambda = 0$ 得 $\lambda^\star = \tfrac15$ 与 $d^\star = \tfrac15 - \tfrac1{10} = \tfrac1{10}$。拉格朗日函数在 $\lambda^\star$ 处的极小值点正是达到共轭上确界的点 $\mathbf{x} = -\lambda^\star\mathbf{a} = (-0.2, -0.4)$。直接验证可知 $\mathbf{a}^\top\mathbf{x} = -1 = b$ 且 $f(\mathbf{x}) = \tfrac12(0.04 + 0.16) = \tfrac1{10} = d^\star$，于是弱对偶性认证了 $\mathbf{x}$ 为最优。这与 :numref:`subsec_mdl-closest-point` 中的投影公式 $(b / \|\mathbf{a}\|^2)\,\mathbf{a}$ 完全一致（只是换了一个超平面）——原始问题有两个变量，而对偶问题只有一个变量，一行即可解出。

<!--en:28adf05c-->
### Log-Sum-Exp 与熵

<!--en:f28e32a3-->
在深度学习中，softmax 通过取指数并归一化将原始分数转换为概率。为何偏偏是指数函数，而不是其他正函数？log-sum-exp 函数 $\mathrm{lse}(\mathbf{x}) = \log \sum_i e^{x_i}$ 的共轭给出了简洁的回答。令 $\Delta = \{\mathbf{p} : \mathbf{p} \succeq 0,\ \mathbf{1}^\top\mathbf{p} = 1\}$ 表示概率单纯形，$H(\mathbf{p}) = -\sum_i p_i \log p_i$ 表示 Shannon 熵。

<!--en:9985e750-->
为了计算 $\mathrm{lse}^*(\mathbf{p}) = \sup_{\mathbf{x}} \bigl(\mathbf{p}^\top\mathbf{x} - \mathrm{lse}(\mathbf{x})\bigr)$，先检查上确界何时有限。若某个坐标 $p_i$ 为负，令 $x_i \to -\infty$ 会使 $\mathbf{p}^\top\mathbf{x}$ 趋于 $+\infty$ 而 $\mathrm{lse}(\mathbf{x})$ 保持有界，因此上确界为 $+\infty$。若 $\mathbf{1}^\top\mathbf{p} \neq 1$，将所有坐标统一平移常数 $\mathbf{x} = c\mathbf{1}$ 得 $c(\mathbf{1}^\top\mathbf{p} - 1) - \log n$（因 $\mathrm{lse}(c\mathbf{1}) = c + \log n$），当 $c \to \pm\infty$ 时同样发散。因此 $\mathrm{lse}^*(\mathbf{p})$ 仅在概率单纯形 $\Delta$ 上有限。

<!--en:4eea0f23-->
对于 $\Delta$ 内部的 $\mathbf{p}$（所有 $p_i > 0$），令关于 $\mathbf{x}$ 的梯度为零给出 $\mathrm{softmax}(\mathbf{x}) = \mathbf{p}$，其解为 $\mathbf{x} = \log\mathbf{p}$（相差一个加性常数），对应取值为 $\sum_i p_i \log p_i$。若 $\mathbf{p}$ 位于 $\Delta$ 的边界上（某些 $p_i = 0$），由于 softmax 输出恒严格为正，不存在有限极大值点；然而令这些坐标 $x_i \to -\infty$ 仍趋近同一数值，因此在标准约定 $0 \log 0 = 0$ 下该公式连续延拓到整个 $\Delta$。由于 $\mathrm{lse}$ 处处凸且有限，有 $\mathrm{lse}^{**} = \mathrm{lse}$，给出共轭对

<!--en:5a8c8d02-->
用语言解读 :eqref:`eq_mdl-opt-lse-entropy` 的第二行：log-sum-exp 是期望分数 $\mathbf{p}^\top\mathbf{x}$ 与熵奖励 $H(\mathbf{p})$ 之和在所有 $n$ 元分布上的最大值。哪个分布取到这一最大值？由 Fenchel–Young 不等式的取等条件，正是 $\mathbf{p} = \nabla\mathrm{lse}(\mathbf{x})$，其第 $i$ 个分量为 $\partial\,\mathrm{lse}/\partial x_i = e^{x_i} / \sum_j e^{x_j}$——恰是 softmax（我们在 :numref:`sec_mdl-convexity` 中算过它的 Hessian 矩阵）。换言之，在所有达到相同期望分数 $\mathbf{p}^\top\mathbf{x}$ 的分布中，softmax 是熵最大的一个，与 :numref:`subsec_mdl-max-entropy-derivation` 的最大熵推导相呼应（练习 :exref:`ex_mdl-lagrangian-duality-max-entropy` 则从约束侧推导 softmax）。若没有熵项，在 $\Delta$ 上最大化 $\mathbf{p}^\top\mathbf{x}$ 会把全部概率质量压在 $\arg\max_i x_i$ 上；加入熵后，这种硬选择便被柔化为光滑的概率分布。将同一共轭构造应用于 $f$-散度的凸生成函数，即得到用于训练 $f$-GAN 的变分下界（:numref:`sec_mdl-f-gan-dual`）。

<!--en:20a08b01-->
## 实战示例

<!--en:320f6403-->
下面我们剖析三个示例，看看对偶性在实践中揭示了什么。在支持向量机中，互补松弛性将解集中在少数数据点上，同时对偶形式仅通过内积暴露数据。在注水算法中，拉格朗日乘子带有实实在在的工程单位——每单位功率换来的通信速率。最后，一个一维非凸问题展示了凸性所避免的严格对偶间隙。

<!--en:f15cda19-->
### 支持向量机对偶

<!--en:c216616e-->
给定线性可分训练数据 $(\mathbf{x}_i, y_i)$（标签 $y_i \in \{\pm 1\}$），支持向量机 :cite:`Boser.Guyon.Vapnik.1992` 寻找具有最大间隔的分离超平面 $\mathbf{w}^\top\mathbf{x} + b = 0$。其原始问题为

<!--en:d5ee7aa7-->
由于点 $\mathbf{x}$ 到超平面的距离为 $|\mathbf{w}^\top\mathbf{x} + b| / \|\mathbf{w}\|$（:numref:`sec_mdl-geometry-linear-algebraic-ops`），两条间隔超平面 $\mathbf{w}^\top\mathbf{x} + b = \pm 1$ 分别位于决策边界两侧距离 $1/\|\mathbf{w}\|$ 处，相距 $2/\|\mathbf{w}\|$。因此最小化 $\tfrac12\|\mathbf{w}\|^2$ 等价于最大化间隔。这是一个凸二次规划，每个训练样本对应一条仿射不等式约束。由于约束均为仿射，Slater 条件只要求存在可行点——将任意分离超平面 $(\mathbf{w}, b)$ 缩放直至每个点的间隔至少为 $1$ 即可得到。由此强对偶性得到保证。

<!--en:e4ee6636-->
为每条约束引入非负乘子 $\alpha_i \ge 0$ 并构造拉格朗日函数：

<!--en:df442b4c-->
要计算对偶函数 $q(\boldsymbol{\alpha}) = \inf_{\mathbf{w}, b} \mathcal{L}$，先注意到 $\mathcal{L}$ 关于未受惩罚的偏置项 $b$ 是仿射的，系数为 $-\sum_i \alpha_i y_i$。除非该系数为零，令 $b \to \pm\infty$ 会把 $\mathcal{L}$ 推向 $-\infty$，因此只要 $\sum_i \alpha_i y_i \neq 0$ 就有 $q(\boldsymbol{\alpha}) = -\infty$。这里我们看到了 :eqref:`eq_mdl-opt-dual-function` 中有效定义域的实际作用：有限性条件 $\sum_i \alpha_i y_i = 0$ 变成了对偶问题中的一条显式等式约束。在此定义域上 $b$ 项消失，剩下关于 $\mathbf{w}$ 的严格凸二次函数，其唯一极小值点出现在 $\nabla_{\mathbf{w}} \mathcal{L} = \mathbf{0}$ 处：

<!--en:1afe8d33-->
由此最优权重向量是训练输入按其乘子加权的线性组合。将该式代回 $\mathcal{L}$ 即得 **SVM 对偶问题**：

<!--en:8653be82-->
甚至在挑选求解器之前，两个惊人的推论已跃然纸上。第一，互补松弛性 $\alpha_i (1 - y_i(\mathbf{w}^\top\mathbf{x}_i + b)) = 0$ 告诉我们，任何满足 $\alpha_i > 0$ 的点必满足 $y_i(\mathbf{w}^\top\mathbf{x}_i + b) = 1$，恰好落在某条间隔超平面上。这些点就是**支持向量**。在 :numref:`fig_mdl-opt-svm-margin` 中，它们只能出自被圆圈标出的四个点。它们的约束处于活跃状态，其法向量平衡 $\nabla f$（如同 :numref:`fig_mdl-opt-kkt-active-set`），而每个 $\alpha_i = 0$ 的点则从 $\mathbf{w}$ 中彻底消失。第二，训练输入仅通过内积 $\mathbf{x}_i^\top\mathbf{x}_j$ 进入 :eqref:`eq_mdl-opt-svm-dual`。用核函数 $k(\mathbf{x}_i, \mathbf{x}_j)$ 替换这些内积立即就得到非线性分类器——这是原始形式所掩盖的结构。

<!--en:191df6e3-->
![下方代码单元所用八个点的最大间隔分离。实线为决策边界 $\mathbf{w}^{\star\top}\mathbf{x} + b^\star = 0$，其中 $\mathbf{w}^\star = (\tfrac47, \tfrac47)$ 且 $b^\star = -\tfrac37$。虚线为间隔超平面 $\mathbf{w}^{\star\top}\mathbf{x} + b^\star = \pm 1$，间距为 $2/\|\mathbf{w}^\star\|$。只有位于间隔超平面上的四个圆圈标记点才可能具有 $\alpha_i > 0$。](../img/mdl-opt-svm-margin.svg)

<!--en:8796a539-->
注意等式约束 $\sum_i \alpha_i y_i = 0$ 完全源于未受惩罚的偏置项 $b$ 使拉格朗日函数在某一方向上呈仿射性。为了让对偶可行集简单如非负象限（其投影只需把负元素裁剪为零），我们在代码中求解一个紧密相关的变体，将偏置折入权重：给每个输入增广常数特征 $\tilde{\mathbf{x}}_i = (\mathbf{x}_i, 1)$，设 $\tilde{\mathbf{w}} = (\mathbf{w}, b)$，并在 $y_i \tilde{\mathbf{w}}^\top \tilde{\mathbf{x}}_i \ge 1$ 约束下最小化 $\tfrac12\|\tilde{\mathbf{w}}\|^2$。由于该变体也惩罚 $b$，其决策边界可能与 :eqref:`eq_mdl-opt-svm-primal` 略有不同；作为回报，其拉格朗日函数对每个原始变量都严格凸，从而消除了等式约束。定义 $\mathbf{Q}_{ij} = y_i y_j \tilde{\mathbf{x}}_i^\top \tilde{\mathbf{x}}_j$，对偶问题化为

<!--en:b25ab82b-->
即非负象限上的凹二次规划。应用投影梯度上升——将 :numref:`subsec_mdl-projected-gd` 的更新步长反号——以安全步长 $\eta = 1/\lambda_{\max}(\mathbf{Q})$ 迭代 $\boldsymbol{\alpha} \leftarrow \max(\mathbf{0},\, \boldsymbol{\alpha} + \eta\,(\mathbf{1} - \mathbf{Q}\boldsymbol{\alpha}))$。让我们在平面上的八个点上运行该上升算法，检验三条预测：恢复出的超平面能否分离数据？所有正乘子是否都落在间隔为 $1$ 的点上？对偶值是否等于原始值？

<!--en:9455b74d-->
全部三条预测都成立。有四个乘子为正，恰好就是那四个间隔为 $1$ 的点；其余四个点的间隔介于 $1.29$ 到 $2.43$ 之间且 $\alpha_i = 0$。打印的数字与精确解 $\tilde{\mathbf{w}}^\star = (\tfrac47, \tfrac47, -\tfrac37)$——即 $\mathbf{w}^\star = (\tfrac47, \tfrac47)$、$b^\star = -\tfrac37$——吻合，$p^\star = d^\star = \tfrac{41}{98} \approx 0.418367$，对偶间隙接近 $10^{-16}$。（原始值与对偶值相等也可直接由最优点处的恒等式 $\sum_i \alpha_i^\star = \|\tilde{\mathbf{w}}^\star\|^2$ 推出，见练习 :exref:`ex_mdl-constrained-optimization-duality-offset-folded-svm-dual`a。）

<!--en:130d0530-->
打印输出还凸显了理解对偶解时的一个微妙之处。由于原始目标 $\tfrac12\|\tilde{\mathbf{w}}\|^2$ 严格凸，原始最优解 $\tilde{\mathbf{w}}^\star$ 是唯一的；但对偶最优解 $\boldsymbol{\alpha}^\star$ *并不唯一*。这里 $\mathbf{Q} = \mathbf{G}\mathbf{G}^\top$，其中 $\mathbf{G}$ 是以 $y_i\tilde{\mathbf{x}}_i^\top$ 为行的 $8 \times 3$ 矩阵，因此 $\mathbf{Q}$ 的秩至多为 $3$。四个支持向量对应 $\mathbb{R}^3$ 中的四个向量，它们必然线性相关：存在支撑在这四个索引上的非零向量 $\mathbf{d}$ 满足 $\mathbf{G}^\top\mathbf{d} = \mathbf{0}$。沿 $\mathbf{d}$ 移动 $\boldsymbol{\alpha}^\star$ 既不改变二次项（因为 $\mathbf{Q}\mathbf{d} = \mathbf{0}$），也不改变线性项（因为每个支持向量的间隔均为 $1$：$\mathbf{1}^\top\mathbf{d} = \sum_i d_i\, y_i\tilde{\mathbf{w}}^{\star\top}\tilde{\mathbf{x}}_i = \tilde{\mathbf{w}}^{\star\top}\mathbf{G}^\top\mathbf{d} = 0$）。因此整条线段上的乘子向量都是最优的，全部给出相同的 $\tilde{\mathbf{w}}^\star$ 与相同的对偶值；从 $\mathbf{0}$ 出发的投影上升只是返回了该线段上的一点。在线段的每个端点处，四个间隔为 $1$ 的点中实际上有一个满足 $\alpha_i = 0$（练习 :exref:`ex_mdl-constrained-optimization-duality-offset-folded-svm-dual`c）。请记住互补松弛性是单向的：$\alpha_i > 0$ 保证间隔为 $1$，但间隔为 $1$ 并不迫使 $\alpha_i > 0$。

<!--en:c48a714f-->
### 注水算法

<!--en:5b6754a6-->
第二个实战示例既有闭式解，又有令人难忘的物理图像。假设一台发射机必须将总功率预算 $P$ 分配给 $n$ 条独立的通信信道。信道 $i$ 的背景噪声功率为 $N_i > 0$，向其分配功率 $P_i \ge 0$ 可获得每次使用 $\log(1 + P_i / N_i)$ 奈特的传输速率 :cite:`Cover.Thomas.1999`。（Cover 与 Thomas 对实高斯信道包含因子 $\tfrac12$，这只会缩放下文中的拉格朗日乘子而不改变最优分配。）为了最大化总速率，我们求解

<!--en:70620c6d-->
最大化凹函数 $U$ 等价于在仿射约束下最小化凸函数 $-U$。由于存在严格为正的可行分配，Slater 条件成立，KKT 条件既必要又充分。为预算等式 $\sum_i P_i - P = 0$ 引入乘子 $\nu$，为非负约束 $-P_i \le 0$ 引入乘子 $\lambda_i \ge 0$，$-U$ 的拉格朗日函数平稳性写为

<!--en:4e29a72a-->
现在读出两种情形。凡是信道 $i$ 获得正功率（$P_i > 0$）时，互补松弛性迫使 $\lambda_i = 0$，于是 $N_i + P_i = 1/\nu$：每条活跃信道最终都达到完全相同的总液面 $1/\nu$。凡是信道 $i$ 未获分配功率（$P_i = 0$）时，对偶可行性 $\lambda_i = \nu - 1/N_i \ge 0$ 要求 $N_i \ge 1/\nu$。记这一共同阈值为 $\theta = 1/\nu$，最优分配便呈现紧凑形式

<!--en:b5214aa9-->
这就是经典的**注水**（water-filling）法则。把每条信道想象成一个池底高度为 $N_i$ 的水池，向这组水池中注入总量为 $P$ 的水。正如 :numref:`fig_mdl-opt-water-filling` 所示，水面会稳定在统一高度 $\theta$，向最安静的信道注入最多功率，而池底高于 $\theta$ 的水池则滴水不沾。由于 $\sum_i \max(\theta - N_i, 0)$ 连续、分段线性，在 $\theta \le \min_i N_i$ 时为零且在 $\theta > \min_i N_i$ 时严格递增，任意预算 $P > 0$ 都唯一确定水位 $\theta$，二分法即可轻松求出。（:numref:`subsec_mdl-projected-gd` 中的单纯形投影具有完全相同却上下颠倒的阈值结构：从每个坐标减去统一水平并在零处裁剪。）

<!--en:b05e09bd-->
![下方代码单元中噪声基底与预算对应的注水分配：向池底高度为 $N_i$ 的水池注入 $P=3$ 单位功率，将最安静的三条信道注满至共同水位 $\theta=1/\nu^\star\approx1.43$（各自获得 $P_i^\star=\theta-N_i$），而池底高于 $\theta$ 的两个水池不分配任何功率，正如互补松弛性所要求。](../img/mdl-opt-water-filling.svg)

<!--en:f6a6baeb-->
影子价格命题立即赋予了 $\nu^\star$ 鲜明的工程含义。由于最大化 $U$ 等价于最小化 $-U$，将预算从 $P$ 放松到 $P + v$ 会使 $-U^\star$ 以速率 $-\nu^\star$ 变化，因此 $\mathrm{d}U^\star / \mathrm{d}P = \nu^\star = 1/\theta$：最优乘子正是每增加一单位额外功率所换来的额外通信速率。让我们计算五条信道的注水分配，并在 $P \pm 10^{-4}$ 处用有限差分检验这一影子价格预测。

<!--en:41b0307d-->
功率预算在机器精度内得到满足，三条活跃信道全部齐平于共同水位 $\theta = (3 + 0.1 + 0.4 + 0.8)/3 \approx 1.4333$，而噪声在 $1.6$ 与 $2.5$ 的两条信道保持干涸，正如对偶可行性所要求。此外，乘子 $\nu^\star = 1/\theta = 0.697674$ 在全部六位打印数字上与有限差分灵敏度 $\mathrm{d}U^\star / \mathrm{d}P$ 完全一致。

<!--en:9e5deb0e-->
### 显式对偶间隙

<!--en:9c3ae3c3-->
弱对偶性对每个问题都成立，但强对偶性不然。一个一维非凸示例让对偶间隙具象可见。在定义域 $\mathcal{D} = [0, 1]$ 上，考虑

<!--en:5b958b5c-->
由于 $f(x) = -x^2$ 是凹函数而非凸函数，该问题非凸。可行集为 $[0, \tfrac12]$，极小值位于右端点 $p^\star = f(\tfrac12) = -\tfrac14$。我们仅对约束 $g(x) \le 0$ 取对偶，保留 $\mathcal{D} = [0, 1]$ 作为硬定义域约束，使 :eqref:`eq_mdl-opt-dual-function` 中的下确界在 $[0, 1]$ 上取值（弱对偶性照常适用）。对任意 $\lambda \ge 0$，拉格朗日函数 $\mathcal{L}(x, \lambda) = -x^2 + \lambda(x - \tfrac12)$ 关于 $x$ 为凹函数，因此它在 $[0, 1]$ 上的极小值必在两个端点之一取到：$\mathcal{L}(0, \lambda) = -\lambda/2$ 或 $\mathcal{L}(1, \lambda) = \lambda/2 - 1$。由此，

<!--en:8f787b2a-->
正如理论所保证，它是分段线性的凹函数。两条直线交于 $\lambda^\star = 1$，此处 $d^\star = -\tfrac12 < -\tfrac14 = p^\star$：存在严格为 $\tfrac14$ 的对偶间隙。让我们将 $q(\lambda)$ 与 $p^\star$ 并排绘制，把这条非凸对偶曲线与本节开头的裁剪曲线做对比。

<!--en:4f77df99-->
与平滑上升并触及 $p^\star$ 的裁剪曲线不同，这座帐篷状曲线在 $-\tfrac12$ 处见顶，整整低于原始最优值四分之一。注意这里显然存在严格可行点——$x = \tfrac14$ 位于 $\mathcal{D}$ 内部且 $g(\tfrac14) = -\tfrac14 < 0$——因此间隙完全源于缺乏凸性，而非 Slater 条件失效。回到 :numref:`fig_mdl-opt-primal-dual-gap` 的图 (b)，像曲线 $\{(u, -(u + \tfrac12)^2) : u \in [-\tfrac12, \tfrac12]\}$ 向下弯曲，因此没有任何位于 $\mathcal{A}$ 下方的支撑线能够够到 $(0, p^\star)$；最高的那条斜率为 $-1$，只能认证 $-\tfrac12$。

<!--en:95b911ce-->
还有两项开放挑战值得铭记。第一，对于非凸问题，对偶只能界定最优值而未必能达到它。第二，即便鞍点存在，同步更新 $\mathbf{x}$ 与 $\boldsymbol{\lambda}$ 也可能无法收敛，这是极小–极大训练的核心难题。虽然训练整个深度网络是非凸的，但它的许多构建模块（投影、裁剪更新、末层拟合以及凸信赖域子问题）都是凸的，本节的所有结论都直接适用。不过到目前为止，本章中的每一项推导都假设了精确实数运算；下一节我们将转向当有限浮点精度——而非优化算法本身——决定结果时会发生什么。

<!--en:30ac03ff-->
## 小结

<!--en:859aafdf-->
对于任意约束优化问题，拉格朗日对偶函数 $q(\boldsymbol{\lambda}, \boldsymbol{\nu}) = \inf_{\mathbf{x} \in \mathcal{D}} \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})$ 都是凹函数且满足弱对偶性 $q(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le p^\star$，因此每组 $\boldsymbol{\lambda} \succeq 0$ 都认证了原始最优值的一个下界。当原始问题为凸且满足 Slater 条件（对所有非仿射不等式存在严格可行点）时，强对偶性闭合对偶间隙（$d^\star = p^\star$），且可达的原始–对偶最优解构成拉格朗日函数的鞍点。对于线性约束，对偶函数归结为凸共轭 $q(\boldsymbol{\lambda}) = -f^*(-\mathbf{A}^\top\boldsymbol{\lambda}) - \mathbf{b}^\top\boldsymbol{\lambda}$，从而将 log-sum-exp 与负熵等共轭对直接转化为对偶形式。在强对偶性下，最优乘子充当影子价格（在 $p^\star$ 可微处有 $\lambda_i^\star = -\partial p^\star / \partial u_i$ 和 $\nu_j^\star = -\partial p^\star / \partial v_j$），这解释了为何权重衰减在凸损失下等价于范数约束、为何 SVM 乘子在非支持向量处为零，以及为何注水算法中的乘子 $1/\theta$ 度量每单位功率换来的通信速率。缺少凸性时可能保留严格对偶间隙，正如在 $[0, 1]$ 上受 $x \le \tfrac12$ 约束最小化 $-x^2$ 所展示的那样。

<!--en:2294243a-->
## 练习

<!--en:3cb5eba8-->
1. **共轭对**。根据 :eqref:`eq_mdl-opt-conjugate` 计算以下各函数的共轭。
    1. $f(\mathbf{x}) = \lambda\|\mathbf{x}\|_1$，其中 $\lambda > 0$。
    1. $f(\mathbf{x}) = \tfrac12 \mathbf{x}^\top \mathbf{A} \mathbf{x}$，其中 $\mathbf{A} \succ 0$。Fenchel–Young 不等式（:eqref:`eq_mdl-opt-fenchel-young`）对这一对共轭断言了什么？
    1. $\mathbb{R}$ 上的 softplus 函数 $f(t) = \log(1 + e^t)$。logit $t$ 对软标签 $p \in [0, 1]$ 的二元交叉熵为 $\log(1 + e^t) - pt$。利用 Fenchel–Young 不等式证明它不小于二元熵 $H(p) = -p\log p - (1-p)\log(1-p)$，且等号成立当且仅当 $p = 1/(1 + e^{-t})$（即 $t$ 的 sigmoid）。将两者之差写作 KL 散度。
    1. :numref:`subsec_mdl-recognizing-convexity` 中的双阱函数 $\phi_0(x) = (x^2 - 1)^2$（即该处的 $\phi$ 去掉倾斜项 $x/2$）不是凸函数。求其凸包络 $\phi_0^{**}$ 以及满足 $\phi_0^{**} < \phi_0$ 的点集。

   *改编自 Boyd 与 Vandenberghe，[Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/)，例 3.22 与例 3.26。*
   :exlabel:`ex_mdl-convexity-conjugate-pairs`

<!--en:9843fc77-->
1. **最大熵与温度**。概率向量 $\mathbf{p} \in \mathbb{R}^n$ 的熵为 $H(\mathbf{p}) = -\sum_i p_i \log p_i$。本练习从约束侧推导 softmax。
    1. 用单个拉格朗日乘子在 $\sum_i p_i = 1$ 下最大化 $H$，暂时忽略符号约束 $p_i \ge 0$。证明唯一的平稳点是均匀分布。为何忽略符号约束不会改变答案？
    1. 固定不全相等的分数 $s_1, \ldots, s_n$ 以及严格介于 $\min_i s_i$ 与 $\max_i s_i$ 之间的目标值 $\bar s$，再添加约束 $\sum_i p_i s_i = \bar s$。证明极大值点为 $\mathbf{p} = \mathrm{softmax}(\beta\mathbf{s})$，其中标量 $\beta$ 由分数约束的乘子决定。证明 $\mathrm{softmax}(\beta\mathbf{s})$ 下的平均分数随 $\beta$ 严格递增，因此恰有一个 $\beta$ 满足目标。
    1. 记最大熵为 $H^\star(\bar s)$。证明 $\mathrm{d}H^\star / \mathrm{d}\bar s = -\beta$，即乘子为分数约束定价，正如 :numref:`subsec_mdl-closest-point` 中的乘子为偏移 $b$ 定价一样。对于哪些目标 $\bar s$，$\beta$ 为负？当 $\bar s$ 趋近 $\max_i s_i$ 时，softmax 温度 $1/\beta$ 如何变化？
   :exlabel:`ex_mdl-lagrangian-duality-max-entropy`

<!--en:86524813-->
1. **$\ell_1$ 最小化的对偶凭证**。基追踪（basis pursuit）

   $$\min_{\mathbf{x}}\; \|\mathbf{x}\|_1 \quad \textrm{subject to} \quad \mathbf{A}\mathbf{x} = \mathbf{b},$$

   其中 $\mathbf{A} \in \mathbb{R}^{m \times n}$ 且 $m < n$，为欠定线性方程组选取稀疏解。其约束为仿射约束，因此 Slater 条件只需存在可行点，只要方程组有解即保证 $d^\star = p^\star$。$\|\cdot\|_1$ 的共轭是盒 $\{\mathbf{y} : \|\mathbf{y}\|_\infty \le 1\}$ 的指示函数。
    1. 利用 :eqref:`eq_mdl-opt-dual-conjugate` 的等式形式证明：将 $\boldsymbol{\nu}$ 替换为 $-\boldsymbol{\nu}$ 后，对偶问题为 $\max_{\boldsymbol{\nu}} \mathbf{b}^\top \boldsymbol{\nu}$，受约束于 $\|\mathbf{A}^\top \boldsymbol{\nu}\|_\infty \le 1$。
    1. 对 $\mathbf{A} = (1\;\; 2)$ 与 $b = 2$ 手工求解原始与对偶问题，并验证 $d^\star = p^\star$。
    1. 设 $\mathbf{x}^\star$ 与 $\boldsymbol{\nu}^\star$ 为最优解。证明凡是 $|(\mathbf{A}^\top \boldsymbol{\nu}^\star)_i| < 1$ 处必有 $x_i^\star = 0$，且凡是 $x_i^\star \neq 0$ 处必有 $(\mathbf{A}^\top \boldsymbol{\nu}^\star)_i = \mathrm{sign}(x_i^\star)$。给定满足 $\mathbf{A}\mathbf{x} = \mathbf{b}$ 的候选点 $\mathbf{x}$，向量 $\boldsymbol{\nu}$ 必须满足哪些条件才能在不求解问题的情况下认证 $\mathbf{x}$ 为最优？

<!--en:0d13d622-->
1. **支持向量与对偶值**。对于将偏置折入权重的 SVM 对偶问题 :eqref:`eq_mdl-opt-svm-dual-folded`，设 $\boldsymbol{\alpha}^\star$ 为最优解且 $\tilde{\mathbf{w}}^\star = \sum_i \alpha_i^\star y_i \tilde{\mathbf{x}}_i$。
    1. 写出非负象限上对偶问题的 KKT 条件，证明 $\sum_i \alpha_i^\star = \|\tilde{\mathbf{w}}^\star\|^2$。由此推出对偶最优值等于原始最优值 $\tfrac12 \|\tilde{\mathbf{w}}^\star\|^2$。
    1. 证明删去一个满足 $\alpha_j^\star = 0$ 的训练点后，其余乘子对缩减后的问题仍然最优，且 $\tilde{\mathbf{w}}^\star$ 保持不变。在留一交叉验证中，用其余 $n - 1$ 个点训练的 SVM 对 $n$ 个样本逐一分类。由此推出，对任意最优 $\boldsymbol{\alpha}^\star$，留一错误率至多等于 $\alpha_i^\star > 0$ 的样本比例。哪一个最优 $\boldsymbol{\alpha}^\star$ 给出最紧的上界？
    1. [code] SVM 代码单元中的矩阵 $\mathbf{Q}$ 的秩为 $3$。设 $S$ 为满足 $\alpha_i^\star > 0$ 的四个索引，$\mathbf{G}_S$ 为 `G` 对应的四行。求满足 $\mathbf{G}_S^\top\mathbf{d} = \mathbf{0}$ 的非零向量 $\mathbf{d} \in \mathbb{R}^4$（对 $\mathbf{G}_S^\top$ 使用 `np.linalg.svd`），并沿两个方向移动 $\boldsymbol{\alpha}^\star_S + t\mathbf{d}$ 直至某个坐标触零。验证两个端点均对偶可行、对偶值为 $\tfrac{41}{98}$ 且给出相同的 $\tilde{\mathbf{w}}^\star$。在每个端点处，哪一个间隔为 $1$ 的点满足 $\alpha_i = 0$？这对于从乘子中辨认“支持向量”意味着什么？（你应当得到两个端点 $(0, 0.204, 0, 0, 0, 0.192, 0, 0.441)$ 与 $(0.204, 0, 0, 0, 0, 0.273, 0, 0.359)$。）
   :exlabel:`ex_mdl-constrained-optimization-duality-offset-folded-svm-dual`

<!--en:f06790ef-->
1. [code] **梯度下降–上升**。● 原始–对偶方法与 GAN 训练同时对极小化变量做梯度下降、对极大化变量做梯度上升。
    1. 对于以原点为鞍点的双线性博弈 $\min_x \max_y\, xy$，将同步下降–上升 $x \leftarrow x - \eta y$、$y \leftarrow y + \eta x$ 写作线性映射。证明对任意 $\eta > 0$，从任何非零起点出发都会沿螺旋线远离鞍点。证明交替版本（其中 $y$ 更新使用新的 $x$）是行列式为 $1$ 的线性映射。当 $\eta < 2$ 时，其迭代序列会如何演化？
    1. 在 :numref:`subsec_mdl-closest-point` 最近点问题的拉格朗日函数 $\mathcal{L}(\mathbf{x}, \nu) = \tfrac12\mathbf{x}^\top \mathbf{x} + \nu(\mathbf{a}^\top \mathbf{x} - b)$ 上运行同步下降–上升，此处取 $\mathbf{a} = (1, 2)$、$b = 1$，从 $\mathbf{x} = \mathbf{0}$、$\nu = 0$ 出发。求迭代收敛到 $(\mathbf{x}^\star, \nu^\star)$ 的步长范围。通过分析更新作用于 $(\mathbf{a}^\top \mathbf{x} / \|\mathbf{a}\|, \nu)$ 以及 $\mathbf{x}$ 正交于 $\mathbf{a}$ 的分量时的特征值来推导这一范围。
    1. 向双线性博弈的目标中加入 $\tfrac{\epsilon}{2} x^2$（$0 < \epsilon \le 2$）。现在同步下降–上升在哪些步长下收敛？上一小问的拉格朗日函数中哪一项扮演了 $\epsilon$ 的角色？
   :exlabel:`ex_mdl-lagrangian-duality-descent-ascent`

<!--en:1194be41-->
1. [code] **无凸性时的惩罚与约束**。● 对于凸损失，:numref:`subsec_mdl-weight-decay-duality` 表明权重衰减与范数约束刻画相同的解。现在改用非凸一维损失 $\ell(w) = (w - 1)^2 (w - 3)^2 - w$，其局部极小值位于 $w = 1.16$ 与 $w = 3.11$ 附近。
    1. 在精细的 $w$ 网格上，对对数网格上的 $\lambda$ 计算惩罚极小值点 $w_\lambda = \mathrm{argmin}_w\, \ell(w) + \tfrac\lambda2 w^2$，并对 $r \in [0, 3.2]$ 计算约束最优值 $p^\star(r) = \min \{\ell(w) : w^2 \le r^2\}$。将点 $(w_\lambda^2, \ell(w_\lambda))$ 绘制在曲线 $(r^2, p^\star(r))$ 上方。哪些预算 $r$ 永远不会成为任何惩罚极小值点的范数 $|w_\lambda|$？
    1. 证明 $w_\lambda$ 最小化 $\ell(w) + \tfrac\lambda2 w^2$，当且仅当过 $(w_\lambda^2, \ell(w_\lambda))$ 且斜率为 $-\tfrac\lambda2$ 的直线位于集合 $\{(w^2, \ell(w)) : w \in \mathbb{R}\}$ 中所有点的下方。结合这一点与 :numref:`fig_mdl-opt-primal-dual-gap` 的支撑线图像解释缺失的预算区间。
    1. 在缺失区间中选定一个约束活跃的预算 $r$。按正文写法将约束写为 $\tfrac12 w^2 \le \tfrac12 r^2$，计算约束解的 KKT 乘子 $\lambda$，并找出一个使该 $\lambda$ 下的惩罚目标更低的点。计算该约束问题的对偶间隙 $p^\star(r) - d^\star(r)$。
   :exlabel:`ex_mdl-lagrangian-duality-penalty-nonconvex`

<!--en:c7b7aec4-->
1. [extended] **熵正则化最优传输**。●● 给定概率向量 $\mathbf{p} \in \mathbb{R}^n$、$\mathbf{r} \in \mathbb{R}^m$ 以及代价矩阵 $\mathbf{C} \in \mathbb{R}^{n \times m}$，最优传输寻找将质量 $\mathbf{p}$ 搬运至质量 $\mathbf{r}$ 的最便宜方案 $\boldsymbol{\Gamma}$，

   $$\mathrm{OT} = \min_{\boldsymbol{\Gamma} \ge 0}\; \sum_{i,j} C_{ij} \Gamma_{ij} \quad \textrm{subject to} \quad \boldsymbol{\Gamma} \mathbf{1} = \mathbf{p}, \;\; \boldsymbol{\Gamma}^\top \mathbf{1} = \mathbf{r},$$

   这是一个含 $nm$ 个变量的线性规划。熵正则化 :cite:`Cuturi.2013` 在目标中加入 $\varepsilon \sum_{i,j} \Gamma_{ij} (\log \Gamma_{ij} - 1)$（$\varepsilon > 0$）；记 $\boldsymbol{\Gamma}_\varepsilon$ 为正则化最优解。通过 Sinkhorn 迭代求解它常用于比较概率分布 :cite:`Peyre.Cuturi.2019`。
    1. 用 $\boldsymbol{\phi}^\top (\mathbf{p} - \boldsymbol{\Gamma} \mathbf{1}) + \boldsymbol{\psi}^\top (\mathbf{r} - \boldsymbol{\Gamma}^\top \mathbf{1})$ 表示边缘约束并构造拉格朗日函数。证明 $\boldsymbol{\Gamma}_\varepsilon = \mathrm{diag}(\mathbf{u})\, \mathbf{K}\, \mathrm{diag}(\mathbf{v})$，其中 $K_{ij} = e^{-C_{ij} / \varepsilon}$、$u_i = e^{\phi_i / \varepsilon}$ 且 $v_j = e^{\psi_j / \varepsilon}$。为何可以将非负约束 $\Gamma_{ij} \ge 0$ 从拉格朗日函数中省略？
    1. 证明对偶函数为

       $$q(\boldsymbol{\phi}, \boldsymbol{\psi}) = \mathbf{p}^\top \boldsymbol{\phi} + \mathbf{r}^\top \boldsymbol{\psi} - \varepsilon \sum_{i,j} e^{(\phi_i + \psi_j - C_{ij}) / \varepsilon},$$

       且固定 $\boldsymbol{\psi}$ 对 $\boldsymbol{\phi}$ 精确最大化恰好给出 Sinkhorn 更新 $\mathbf{u} = \mathbf{p} / (\mathbf{K} \mathbf{v})$（按元素除法）。由此推出 Sinkhorn 算法是在凹函数上做分块坐标上升，其对偶值单调不减。为何每一个对偶值都是 $\mathrm{OT}$ 的下界？
    1. 记 $H(\boldsymbol{\Gamma}) = -\sum_{i,j} \Gamma_{ij} \log \Gamma_{ij}$，并假定每个可行方案满足 $\max(H(\mathbf{p}), H(\mathbf{r})) \le H(\boldsymbol{\Gamma}) \le H(\mathbf{p}) + H(\mathbf{r})$。证明 $0 \le \sum_{i,j} C_{ij} (\boldsymbol{\Gamma}_\varepsilon)_{ij} - \mathrm{OT} \le \varepsilon \min(H(\mathbf{p}), H(\mathbf{r}))$。
    1. 设代价落在 $[0, 1]$ 中。在 float64 中，$e^{-x}$ 在 $x$ 超过约 $745$ 时会舍入为零。对哪些 $\varepsilon$，矩阵 $\mathbf{K}$ 的元素会归零？届时乘法更新 $\mathbf{u} = \mathbf{p} / (\mathbf{K}\mathbf{v})$ 会发生什么？解释为何直接更新 $\boldsymbol{\phi}$ 和 $\boldsymbol{\psi}$（用 log-sum-exp 代替与 $\mathbf{K}$ 的乘积）能够避免这一问题。
   :exlabel:`ex_mdl-lagrangian-duality-entropic-ot`

<!--en:35adf513-->
1. [code] **岭回归的对偶**。将 $\min_{\mathbf{w}}\tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|^2 + \tfrac\lambda2\|\mathbf{w}\|^2$（$\mathbf{A} \in \mathbb{R}^{n \times d}$）改写为 $\min_{\mathbf{w}, \mathbf{z}}\tfrac12\|\mathbf{z}\|^2 + \tfrac\lambda2\|\mathbf{w}\|^2$，受约束于 $\mathbf{A}\mathbf{w} - \mathbf{b} - \mathbf{z} = \mathbf{0}$，乘子为 $\boldsymbol{\alpha} \in \mathbb{R}^n$。
    1. 对 $\mathbf{z}$ 与 $\mathbf{w}$ 最小化拉格朗日函数，得到 $\mathbf{z} = \boldsymbol{\alpha}$、$\mathbf{w} = -\mathbf{A}^\top\boldsymbol{\alpha}/\lambda$ 以及对偶函数 $q(\boldsymbol{\alpha}) = -\tfrac12\|\boldsymbol{\alpha}\|^2 - \tfrac1{2\lambda}\boldsymbol{\alpha}^\top\mathbf{A}\mathbf{A}^\top\boldsymbol{\alpha} - \mathbf{b}^\top\boldsymbol{\alpha}$。为何强对偶性成立？
    1. 最大化 $q$，得到 $\boldsymbol{\alpha}^\star = -\lambda(\mathbf{A}\mathbf{A}^\top + \lambda\mathbf{I})^{-1}\mathbf{b}$ 与 $\mathbf{w}^\star = \mathbf{A}^\top(\mathbf{A}\mathbf{A}^\top + \lambda\mathbf{I})^{-1}\mathbf{b}$。解释为何解是 $\mathbf{A}$ 各行的线性组合（如同 SVM 权重向量是数据点的线性组合），以及为何数据仅通过 $\mathbf{A}\mathbf{A}^\top$ 进入计算。
    1. 对 $n = 20$ 个样本与 $d = 50$ 个特征，数值验证原始求解 $(\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I})\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ 与对偶公式在约 $10^{-14}$ 精度内一致，且原始值与对偶值重合。当 $n \ll d$ 时哪一种求解更便宜？将 $\mathbf{A}\mathbf{A}^\top$ 替换为核矩阵会得到什么？
   :exlabel:`ex_mdl-lagrangian-duality-ridge-dual`

<!--en:b81ac181-->
[讨论](https://d2l.discourse.group/t/36860)

<!--en:5c6046df-->
对偶性<br>**拉格朗日对偶函数 · 弱对偶与强对偶 · Slater 条件 · 影子价格 · Fenchel 共轭 · SVM 与注水算法**

<!--en:540d09bf-->
::: {.slide title="当梯度非零时如何认证最优性"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:0bb3660b-->
假设求解 $\min_{\|\mathbf{x}\|_2 \le 1}\tfrac12\|\mathbf{x} - \mathbf{x}_0\|_2^2$（$\mathbf{x}_0 = (3, 4)$）的迭代求解器停在可行点 $\mathbf{x} = (0.55, 0.835)$，其目标值 $f(\mathbf{x}) = 8.01 \ge p^\star$：

<!--en:f701a7a6-->
- **为何无约束检验失效**：在约束最优点 $\mathbf{x}^\star = (0.6, 0.8)$ 处，$\nabla f(\mathbf{x}^\star) = (-2.4, -3.2) \neq \mathbf{0}$。

<!--en:3e61db22-->
- **对偶下界凭证**：对任意 $\lambda \ge 0$，圆盘上有 $\lambda g(\mathbf{x}) \le 0$，因此在整个 $\mathbb{R}^2$ 上最小化 $f(\mathbf{x}) + \lambda g(\mathbf{x})$ 即给出铁板钉钉的下界 $q(\lambda) \le p^\star$。

<!--en:f595dfb0-->
::: {.slide title="将约束折入无约束下界"}

<!--en:1ca48427-->
[对偶问题]{.kicker}

<!--en:09442e20-->
对于裁剪问题（$f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2$，$g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) \le 0$，$\|\mathbf{x}_0\|^2 = 25$），固定任意 $\lambda \ge 0$：

<!--en:b0f4da25-->
- **闭式无约束最小化**：令 $\nabla_{\mathbf{x}}\mathcal{L}(\mathbf{x}, \lambda) = (\mathbf{x} - \mathbf{x}_0) + \lambda\mathbf{x} = \mathbf{0}$，得唯一极小值点 $\mathbf{x}(\lambda) = \frac{\mathbf{x}_0}{1 + \lambda}$。

<!--en:a6f7d250-->
- **计算下界 $q(\lambda) = \mathcal{L}(\mathbf{x}(\lambda), \lambda)$**：
  $$q(\lambda) = \frac{25}{2}\frac{\lambda^2}{(1+\lambda)^2} + \frac{\lambda}{2}\left(\frac{25}{(1+\lambda)^2} - 1\right) = \frac{25}{2}\frac{\lambda}{1 + \lambda} - \frac{\lambda}{2}$$

<!--en:396871de-->
- **最紧下界**：令 $q'(\lambda) = \frac{25}{2(1+\lambda)^2} - \frac12 = 0$ 选出 $\lambda^\star = 4$，此时 $q(4) = 10 - 2 = \mathbf{8 = p^\star}$，立刻证明 $8.01$ 距最优不超过 $0.01$。

<!--en:d8f6f97d-->
::: {.slide title="可视化单位圆盘上的对偶函数"}

<!--en:1ca48427-2-->
[对偶问题]{.kicker}

<!--en:ef3dec2e-->
每个 $\lambda \ge 0$ 都提供一个有效下界 $q(\lambda) \le p^\star = 8$：

<!--en:b9addcaf-->
- 当 $\lambda < 4$ 时，$\mathbf{x}(\lambda)$ 位于圆盘之外（$g > 0$）。

<!--en:4a46c5ed-->
- 当 $\lambda > 4$ 时，$\mathbf{x}(\lambda)$ 被拉入圆盘严格内部（$g < 0$）。

<!--en:37b63ff7-->
- 在 $\lambda^\star = 4$ 处，$\mathbf{x}(4) = (0.6, 0.8)$ 恰好落在边界圆周上（$g = 0$）。

<!--en:f521a4e5-->
::: {.slide title="拉格朗日对偶函数始终为凹"}

<!--en:1ca48427-3-->
[对偶问题]{.kicker}

<!--en:0187b497-->
**拉格朗日对偶函数**是 $\mathcal{L}$ 在 $\mathbf{x} \in \mathcal{D}$ 上的无约束下确界：

<!--en:a91621ee-->
- **普适凹性**：对每个固定 $\mathbf{x}$，$\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})$ 关于 $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 是仿射的。由于仿射直线的逐点下确界必为凹函数，**即便原问题非凸，$q$ 也始终是凹函数**。

<!--en:488fad6a-->
::: {.slide title="弱对偶性与对偶间隙"}

<!--en:1ca48427-4-->
[对偶问题]{.kicker}

<!--en:e15cea5a-->
在对偶可行乘子（$\boldsymbol{\lambda} \succeq \mathbf{0}$）上最大化凹的对偶函数，即定义凸的**对偶问题**：

<!--en:875372b1-->
- **弱对偶性（$d^\star \le p^\star$）的两行证明**：对任意原始可行 $\mathbf{x}$（$g_i(\mathbf{x}) \le 0, h_j(\mathbf{x}) = 0$）与对偶可行 $(\boldsymbol{\lambda} \succeq \mathbf{0}, \boldsymbol{\nu})$，每条惩罚项满足 $\lambda_i g_i(\mathbf{x}) \le 0$ 与 $\nu_j h_j(\mathbf{x}) = 0$：
  $$q(\boldsymbol{\lambda}, \boldsymbol{\nu}) = \inf_{\mathbf{z} \in \mathcal{D}}\mathcal{L}(\mathbf{z}, \boldsymbol{\lambda}, \boldsymbol{\nu}) \le \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu}) = f(\mathbf{x}) + \sum_{i=1}^m \lambda_i g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j h_j(\mathbf{x}) \le f(\mathbf{x})$$

<!--en:78108cda-->
- **对偶间隙与停止凭证**：非负差值 $p^\star - d^\star \ge 0$ 称为**对偶间隙**。任意对偶可行对 $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 均可通过 $f(\mathbf{x}) - p^\star \le f(\mathbf{x}) - q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 直接界定任意原始可行候选点 $\mathbf{x}$ 的次优性。

<!--en:f79c54ae-->
::: {.slide title="Slater 条件与强对偶性"}

<!--en:ba03859a-->
[强对偶性]{.kicker}

<!--en:e4ac947e-->
- **Slater 条件（$\Rightarrow d^\star = p^\star$）**：若原始问题为凸问题（$f, g_i$ 凸，$h_j$ 仿射），且存在点 $\bar{\mathbf{x}} \in \mathrm{relint}(\mathcal{D})$ 满足 $g_i(\bar{\mathbf{x}}) < 0$（对非仿射 $g_i$）、$g_i(\bar{\mathbf{x}}) \le 0$（对仿射 $g_i$）与 $h_j(\bar{\mathbf{x}}) = 0$，则**强对偶性成立**（$d^\star = p^\star$）且对偶最优乘子 $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 存在。

<!--en:7a1b5090-->
- **仿射快捷方式**：当所有不等式均为线性 / 仿射约束（LP、SVM）时，仅需存在可行点即可。

<!--en:142df958-->
::: {.slide title="强对偶性的支撑线几何"}

<!--en:ba03859a-2-->
[强对偶性]{.kicker}

<!--en:861c196b-->
对于单条不等式 $g(\mathbf{x}) \le 0$，构造可达约束值与目标值的上方图集合：

<!--en:6a1a37d9-->
- **可视化 $p^\star$ 与 $q(\lambda)$**：$p^\star$ 是 $\mathcal{A}$ 在纵轴 $u = 0$ 上达到的最低高度 $t$。计算 $q(\lambda) = \inf_{(u,t)\in\mathcal{A}}(t + \lambda u)$ 相当于把斜率为 $-\lambda$ 的直线从下方推高直至支撑 $\mathcal{A}$；它在 $u = 0$ 处的截距即为 $q(\lambda)$。

<!--en:40b4247a-->
- **为何凸性 + Slater 奏效**：凸性使 $\mathcal{A}$ 为凸集，从而在 $(0, p^\star)$ 处存在支撑线；Slater 点 $u = g(\bar{\mathbf{x}}) < 0$ 阻止该支撑线变为竖直线。

<!--en:0bc188e7-->
::: {.slide title="鞍点与极小–极大可交换性"}

<!--en:ba03859a-3-->
[强对偶性]{.kicker}

<!--en:ef6d22c8-->
原始最优与对偶最优是 $\mathcal{L}$ 上极小–极大博弈的两种次序：

<!--en:11695b42-->
- **鞍点等价性**：强对偶 $d^\star = p^\star$ 且两者均可达，当且仅当 $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 是鞍点（$\mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}, \boldsymbol{\nu}) \le \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star) \le \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$）。

<!--en:369a91ec-->
- **KKT 必要性**：对 $\mathbf{x}$ 最小化给出 $\nabla_{\mathbf{x}}\mathcal{L} = \mathbf{0}$，而 $d^\star = p^\star$ 迫使 $\sum_i \lambda_i^\star g_i(\mathbf{x}^\star) = 0$。

<!--en:ed1deffa-->
::: {.slide title="深度学习中的极小–极大博弈：GAN 与鲁棒性"}

<!--en:ba03859a-4-->
[强对偶性]{.kicker}

<!--en:5ccc136e-->
- **原始解恢复与降维**：当 $f$ 严格凸时，$\mathbf{x}^\star = \mathrm{argmin}_{\mathbf{x}}\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 可由 $n$ 变量对偶解恢复原始解（例如当 $n \ll d$ 时的核 SVM）。

<!--en:d5426d44-->
- **GAN 与对抗训练的旋转不稳定性**：在双线性博弈 $\min_x\max_y xy$ 上，同步梯度下降–上升每步将半径乘以 $\sqrt{1 + \eta^2} > 1$，向外螺旋发散，除非使用外梯度或阻尼加以稳定。

<!--en:55b6a930-->
::: {.slide title="作为影子价格的拉格朗日乘子"}

<!--en:cdaeec6a-->
[灵敏度与价格]{.kicker}

<!--en:50ad3a7f-->
如果将约束松弛为 $g_i(\mathbf{x}) \le u_i$ 和 $h_j(\mathbf{x}) = v_j$，最优值能改善多少？令 $p^\star(\mathbf{u}, \mathbf{v})$ 表示扰动后的最优值：

<!--en:028e0d65-->
- **全局灵敏度下界**：在强对偶性与对偶最优解 $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 下，任意对 $(\mathbf{u}, \mathbf{v})$ 可行的 $\mathbf{x}$ 满足：
  $$p^\star(\mathbf{0}, \mathbf{0}) = q(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star) \le f(\mathbf{x}) + \sum_{i=1}^m \lambda_i^\star g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j^\star h_j(\mathbf{x}) \le f(\mathbf{x}) + \boldsymbol{\lambda}^{\star\top}\mathbf{u} + \boldsymbol{\nu}^{\star\top}\mathbf{v}$$
  对扰动可行 $\mathbf{x}$ 取下确界得：
  $$p^\star(\mathbf{u}, \mathbf{v}) \ge p^\star(\mathbf{0}, \mathbf{0}) - \boldsymbol{\lambda}^{\star\top}\mathbf{u} - \boldsymbol{\nu}^{\star\top}\mathbf{v}$$

<!--en:2ee71d49-->
- **微分影子价格**：在 $p^\star(\mathbf{u}, \mathbf{v})$ 于 $(\mathbf{0}, \mathbf{0})$ 可微处，
  $$\lambda_i^\star = -\frac{\partial p^\star}{\partial u_i}(\mathbf{0}, \mathbf{0}), \qquad \nu_j^\star = -\frac{\partial p^\star}{\partial v_j}(\mathbf{0}, \mathbf{0})$$

<!--en:da50e5fc-->
::: {.slide title="权重衰减与范数预算的等价性"}

<!--en:cdaeec6a-2-->
[灵敏度与价格]{.kicker}

<!--en:75e10d57-->
对于凸损失 $\ell(\mathbf{w})$，添加 $\ell_2$ 惩罚与将权重约束在范数球内路径等价：

<!--en:17c7c1c0-->
- **相同的 KKT 平稳性**：两者共享 $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$。

<!--en:99d55019-->
- **双射对应**：惩罚极小值点 $\mathbf{w}_\lambda$ 求解半径为 $r = \|\mathbf{w}_\lambda\|_2$ 的球约束问题，且球约束乘子满足 $\lambda^\star = -\partial p^\star/\partial(\tfrac12 r^2)$。

<!--en:18ad2d61-->
::: {.slide title="数值验证：惩罚项与球投影"}

<!--en:cdaeec6a-3-->
[灵敏度与价格]{.kicker}

<!--en:754fc022-->
在凸最小二乘损失 $\ell(\mathbf{w}) = \tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|_2^2$（$30 \times 5$）上，对 $\lambda \in \{0.1, 1.0, 10.0\}$ 闭式求解岭回归惩罚问题，设 $r = \|\mathbf{w}_\lambda\|_2$，并在 $r$-球上运行 PGD：

<!--en:2c96b715-->
- 范数球上的 PGD 在机器精度（$10^{-16}$）内恢复惩罚解 $\mathbf{w}_\lambda$，且由 $-\mathbf{w}^\top\nabla\ell(\mathbf{w})/r^2$ 恢复的乘子在全部六位小数上与 $\lambda$ 吻合。

<!--en:96041f54-->
::: {.slide title="Fenchel 凸共轭：支撑直线"}

<!--en:d2ab5ffe-->
[凸共轭]{.kicker}

<!--en:65a75c17-->
**凸共轭**（又称 Fenchel 共轭）$f^*(\mathbf{y})$ 用斜率为 $\mathbf{y}$ 的支撑超平面的截距来编码函数 $f(\mathbf{x})$：

<!--en:28214bb8-->
- **恒凸性与双共轭性**：$f^*$ 是关于 $\mathbf{y}$ 的仿射函数的逐点上确界，因此始终为凸。若 $f$ 恰当、闭且凸，则 $f^{**} = f$。

<!--en:dd0b2ccc-->
- **Fenchel–Young 不等式（$\forall\,\mathbf{x}, \mathbf{y}$）**：
  $$\mathbf{y}^\top\mathbf{x} \le f(\mathbf{x}) + f^*(\mathbf{y})$$
  对凸可微 $f$，等号成立当且仅当 $\mathbf{y} = \nabla f(\mathbf{x})$。

<!--en:6e5df341-->
::: {.slide title="四组核心 Fenchel 共轭对"}

<!--en:d2ab5ffe-2-->
[凸共轭]{.kicker}

<!--en:1847b3ff-->
- **二次型**：$\tfrac12\|\mathbf{x}\|_2^2$ 是自共轭的（$\tfrac12\|\mathbf{y}\|_2^2$），而 $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$（$\mathbf{A} \succ \mathbf{0}$）的共轭为 $\tfrac12\mathbf{y}^\top\mathbf{A}^{-1}\mathbf{y}$。

<!--en:7af9ec43-->
- **指数 $\leftrightarrow$ 熵**：$f(x) = e^x$ 在 $y > 0$ 上的共轭为 $f^*(y) = y\log y - y$（在 $x^\star = \log y$ 处取到）。

<!--en:149fc90c-->
- **$\ell_1$ 惩罚 $\leftrightarrow$ $\ell_\infty$ 盒**：$f(\mathbf{x}) = \lambda\|\mathbf{x}\|_1$ 的共轭为 $I_{\{\|\mathbf{y}\|_\infty \le \lambda\}}(\mathbf{y})$。

<!--en:775bb9c9-->
::: {.slide title="线性约束问题的一行对偶"}

<!--en:d2ab5ffe-3-->
[凸共轭]{.kicker}

<!--en:61bf9ddb-->
对于任意线性约束问题 $\min_{\mathbf{x}} f(\mathbf{x})$，受约束于 $\mathbf{A}\mathbf{x} \preceq \mathbf{b}$（或 $\mathbf{A}\mathbf{x} = \mathbf{b}$），对偶函数 $q(\boldsymbol{\lambda})$ 直接归结为 Fenchel 共轭 $f^*$：

<!--en:8760bba9-->
- **实例（半平面中的最近点）**：最小化 $f(\mathbf{x}) = \tfrac12\|\mathbf{x}\|_2^2$，受约束于 $\mathbf{a}^\top\mathbf{x} \le b$，其中 $\mathbf{a} = (1, 2)$（$\|\mathbf{a}\|^2 = 5$）且 $b = -1$。

<!--en:8f97ead0-->
- **利用 $f^*(\mathbf{y}) = \tfrac12\|\mathbf{y}\|_2^2$ 的一行对偶**：
  $$q(\lambda) = -f^*(-\lambda\mathbf{a}) - b\lambda = -\tfrac12\lambda^2\|\mathbf{a}\|_2^2 - b\lambda = \lambda - \tfrac52\lambda^2 \quad (\lambda \ge 0)$$

<!--en:742ac6eb-->
- 令 $q'(\lambda) = 1 - 5\lambda = 0$ 得 $\lambda^\star = \tfrac15$、$d^\star = p^\star = \tfrac{1}{10}$ 以及原始最优解 $\mathbf{x}^\star = -\lambda^\star\mathbf{a} = (-0.2, -0.4)$。

<!--en:f59a4c1d-->
::: {.slide title="Log-Sum-Exp 与负 Shannon 熵"}

<!--en:d2ab5ffe-4-->
[凸共轭]{.kicker}

<!--en:c9be4cad-->
$\mathrm{lse}(\mathbf{x}) = \log\sum_{i=1}^n e^{x_i}$ 的 Fenchel 共轭是概率单纯形 $\Delta$ 上的负 Shannon 熵：

<!--en:fd0dbf9d-->
- **双共轭变分律（$\mathrm{lse}^{**} = \mathrm{lse}$）**：$\mathrm{lse}(\mathbf{x}) = \max_{\mathbf{p} \in \Delta}(\mathbf{p}^\top\mathbf{x} + H(\mathbf{p}))$，在 $\mathbf{p}^\star = \mathrm{softmax}(\mathbf{x})$ 处唯一取到。

<!--en:8ef88646-->
::: {.slide title="推导支持向量机（SVM）对偶"}

<!--en:158c57bf-->
[对偶实例：SVM]{.kicker}

<!--en:f2f8fe4e-->
对于线性可分数据 $\{(\mathbf{x}_i, y_i)\}_{i=1}^n$（$y_i \in \{\pm 1\}$），硬间隔 SVM 通过求解如下凸二次规划来最大化几何间隔 $2/\|\mathbf{w}\|_2$：

<!--en:57672f7c-->
- **构造并最小化拉格朗日函数（$\alpha_i \ge 0$）**：
  $$\mathcal{L}(\mathbf{w}, b, \boldsymbol{\alpha}) = \tfrac12\|\mathbf{w}\|_2^2 + \sum_{i=1}^n \alpha_i\big(1 - y_i(\mathbf{w}^\top\mathbf{x}_i + b)\big)$$
  1. **对 $b$ 最小化**：$\partial_b\mathcal{L} = -\sum_{i=1}^n \alpha_i y_i = 0$（否则 $\inf_b \mathcal{L} = -\infty$）。
  2. **对 $\mathbf{w}$ 最小化**：$\nabla_{\mathbf{w}}\mathcal{L} = \mathbf{w} - \sum_{i=1}^n \alpha_i y_i \mathbf{x}_i = \mathbf{0} \implies \mathbf{w}^\star = \sum_{i=1}^n \alpha_i^\star y_i \mathbf{x}_i$。

<!--en:c1d32d3d-->
::: {.slide title="支持向量与核技巧"}

<!--en:158c57bf-2-->
[对偶实例：SVM]{.kicker}

<!--en:3b063b7b-->
将 $\mathbf{w}^\star = \sum_i \alpha_i^\star y_i \mathbf{x}_i$ 与 $\sum_i \alpha_i y_i = 0$ 代入 $\mathcal{L}$ 即得 **SVM 对偶问题**：

<!--en:3d50d0bf-->
- **支持向量稀疏性**：由互补松弛性，仅当点恰好位于间隔边界 $y_i(\mathbf{w}^{\star\top}\mathbf{x}_i + b^\star) = 1$（活跃约束）时才有 $\alpha_i^\star > 0$。

<!--en:f780dc02-->
- **核技巧**：训练与预测仅通过内积 $\mathbf{x}_i^\top\mathbf{x}_j \mapsto k(\mathbf{x}_i, \mathbf{x}_j)$ 依赖 $\mathbf{x}_i$。

<!--en:3207b5fb-->
::: {.slide title="通过投影梯度上升求解 SVM 对偶"}

<!--en:158c57bf-3-->
[对偶实例：SVM]{.kicker}

<!--en:0ed65246-->
将偏置 $b$ 折入 $\tilde{\mathbf{w}} = (\mathbf{w}, b)$ 并令 $\tilde{\mathbf{x}}_i = (\mathbf{x}_i, 1)$，使对偶问题变为非负象限上的 $\max_{\boldsymbol{\alpha} \succeq \mathbf{0}}\big(\mathbf{1}^\top\boldsymbol{\alpha} - \tfrac12\boldsymbol{\alpha}^\top\mathbf{Q}\boldsymbol{\alpha}\big)$，可用投影梯度上升求解：

<!--en:b00c4e70-->
- 全部 $4$ 个正乘子都落在间隔 $1.0000$ 处，且 $p^\star = d^\star = 41/98 \approx 0.418367$，间隙为 $10^{-16}$。

<!--en:c10b61ee-->
::: {.slide title="跨信道的注水功率分配"}

<!--en:bc8a5ac0-->
[对偶实例：注水算法]{.kicker}

<!--en:c11bcb6d-->
将总功率 $P > 0$ 分配给噪声基底为 $N_i > 0$ 的 $n$ 条信道以最大化总 Shannon 容量：

<!--en:c63d1530-->
- **KKT 平稳性**：为 $\sum_i P_i = P$ 引入乘子 $\nu$，为 $-P_i \le 0$ 引入乘子 $\lambda_i \ge 0$（$\lambda_i P_i = 0$），平稳性要求 $\frac{1}{N_i + P_i} = \nu - \lambda_i$。

<!--en:d9cce500-->
- **统一水位 $\theta = 1/\nu^\star$**：活跃信道注满至 $\theta$（$P_i^\star = \max(\theta - N_i,\, 0)$），其中 $\theta$ 满足：
  $$\sum_{i=1}^n \max(\theta - N_i,\, 0) = P$$

<!--en:142662f4-->
::: {.slide title="验证注水分配及其影子价格"}

<!--en:bc8a5ac0-2-->
[对偶实例：注水算法]{.kicker}

<!--en:325c41bb-->
对于噪声基底 $\mathbf{N} = (0.1, 0.4, 0.8, 1.6, 2.5)$ 与总预算 $P = 3.0$，二分法求得水位 $\theta$，并验证拉格朗日乘子 $\nu^\star = 1/\theta$ 等于边际容量 $\mathrm{d}U^\star / \mathrm{d}P$：

<!--en:3292990f-->
- 最安静的三条信道注满至 $N_i + P_i^\star = \theta = 1.433333$，两条高噪信道（$N_i > \theta$）保持干涸（$P_4^\star = P_5^\star = 0$），且 $\nu^\star = 1/\theta = 0.697674$ 在六位数字上与 $\mathrm{d}U^\star/\mathrm{d}P$ 吻合。

<!--en:23951907-->
::: {.slide title="强对偶性何时失效：显式对偶间隙"}

<!--en:87f9b99b-->
[非凸对偶]{.kicker}

<!--en:70c8d4fc-->
为了看清强对偶性为何需要凸性，在 $\mathcal{D} = [0, 1]$ 上受 $g(x) = x - \tfrac12 \le 0$ 约束最小化*凹*目标 $f(x) = -x^2$（$p^\star = f(\tfrac12) = -\tfrac14$）：

<!--en:e61145f4-->
- 尽管 $x = 1/4$ 严格可行（$g(1/4) = -1/4 < 0$），非凸性仍留下严格对偶间隙 $p^\star - d^\star = 1/4$。

<!--en:72a18dda-->
::: {.slide title="概念检验：对偶下界、价格与水位"}

<!--en:26a317d8-->
[检验理解]{.kicker}

<!--en:aad51b96-->
检验你对对偶凭证、影子价格与注水算法的理解：

<!--en:24bd50c0-->
1. 在圆盘裁剪问题（$p^\star = 8$）中，求解器停在 $f(\mathbf{x}) = 8.01$ 的可行点。无需找出 $\lambda^\star = 4$，未经优化的乘子 $\lambda = 3$（$q(3) = 7.875$）能认证多紧的次优性上界？

<!--en:fa0e6d78-->
2. 将 $(3, 4)$ 裁剪到单位圆盘（$\tfrac12(\|\mathbf{x}\|^2 - 1) \le 0$）时有 $p^\star(0) = 8$ 与最优乘子 $\lambda^\star = 4$。若将约束放松 $u = \tfrac12$（把圆盘放大到半径 $r = \sqrt{2}$），影子价格保证了 $p^\star(\tfrac12)$ 的什么下界？它与真实的 $p^\star(\tfrac12)$ 相比如何？

<!--en:4a34f4e3-->
3. 在噪声基底为 $(0.1, 0.4, 0.8, 1.6, 2.5)$、$P = 3$ 的注水问题中，如何手工算出精确水位 $\theta = 1.433333$？

<!--en:e41de942-->
**解答**：**(1)** 弱对偶性保证 $p^\star \ge q(3) = 7.875$，立即认证 $f(\mathbf{x}) - p^\star \le 8.01 - 7.875 = \mathbf{0.135}$。**(2)** 全局灵敏度下界保证 $p^\star(\tfrac12) \ge p^\star(0) - \lambda^\star u = 8 - 4(\tfrac12) = \mathbf{6.00}$。精确的新最优值为 $\tfrac12(5 - \sqrt{2})^2 \approx \mathbf{6.43} > 6.00$。**(3)** 猜测最安静的 $3$ 条信道活跃，则 $\sum_{i=1}^3(\theta - N_i) = 3\theta - (0.1 + 0.4 + 0.8) = 3 \implies 3\theta = 4.3 \implies \theta = \mathbf{4.3/3 \approx 1.4333}$，且由于 $0.8 < 1.4333 < 1.6$，该猜测自洽。

<!--en:2c677b90-->
::: {.slide title="小结：拉格朗日对偶与共轭"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:ac4e390e-->
| 概念 / 定理 | 数学表述 | 所需假设 | 实际意义 |

<!--en:3f9e48a0-->
| **拉格朗日对偶 $q(\boldsymbol{\lambda}, \boldsymbol{\nu})$** | $\inf_{\mathbf{x} \in \mathcal{D}}\big(f(\mathbf{x}) + \sum_i \lambda_i g_i(\mathbf{x}) + \sum_j \nu_j h_j(\mathbf{x})\big)$ | 无 | 即便原问题非凸，关于 $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 始终为凹 |

<!--en:8503bd9b-->
| **弱对偶性** | $d^\star = \sup_{\boldsymbol{\lambda} \succeq \mathbf{0}, \boldsymbol{\nu}} q(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le p^\star$ | 无 | 任意对偶可行 $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 均认证 $p^\star$ 的一个下界 |

<!--en:32eadba3-->
| **强对偶性（Slater）** | $d^\star = p^\star$ 且存在 $\mathcal{L}$ 的鞍点 | 凸原始问题 + 严格内点 $\bar{\mathbf{x}}$ | 零对偶间隙；KKT 条件既必要又充分 |

<!--en:f2c8c8ba-->
| **影子价格** | $p^\star(\mathbf{u}, \mathbf{v}) \ge p^\star(\mathbf{0}, \mathbf{0}) - \boldsymbol{\lambda}^{\star\top}\mathbf{u} - \boldsymbol{\nu}^{\star\top}\mathbf{v}$ | 强对偶性（$d^\star = p^\star$） | $\lambda_i^\star = -\partial p^\star/\partial u_i$；将权重衰减与范数预算等价 |

<!--en:25c79312-->
| **Fenchel 共轭 $f^*(\mathbf{y})$** | $\sup_{\mathbf{x}}(\mathbf{y}^\top\mathbf{x} - f(\mathbf{x}))$；$\mathbf{y}^\top\mathbf{x} \le f(\mathbf{x}) + f^*(\mathbf{y})$ | 恰当闭凸时 $f^{**} = f$ | 线性约束对偶为 $-f^*(-\mathbf{A}^\top\boldsymbol{\lambda}) - \mathbf{b}^\top\boldsymbol{\lambda}$；$\mathrm{lse}^* = -H$ |
