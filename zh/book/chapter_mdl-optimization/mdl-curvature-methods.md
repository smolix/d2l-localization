<!--en:15e3bac5-->
# 曲率方法：牛顿法、拟牛顿法与信赖域

<!--en:01b52458-->
梯度下降从不测量目标函数的曲率，只是被动承受它：最陡峭的方向锁死了步长，最平缓的方向随之爬行，迭代次数随条件数 $\kappa$ 增长，即便加入动量也仍随 $\sqrt\kappa$ 增长（:numref:`subsec_mdl-momentum-acceleration`）。在贯穿本章的示例 $\tfrac12(x_1^2 + 1000\,x_2^2)$ 上，梯度下降需要 $6{,}908$ 步，带动量仍需 $315$ 步。然而任何人一眼就能解出这个问题：把梯度的每个分量除以对应方向的曲率（$1$ 或 $1000$），一步即可直达最小值。当优化器主动考虑曲率而非仅仅迁就它时，究竟能达到什么境界？

<!--en:151ea6bb-->
经典的答案是牛顿法，它比梯度下降还要早诞生一个半世纪。在每个迭代点，牛顿法用二次函数局部近似目标，并直接跳到该二次近似的最小值点。本节将考察这一步收敛有多快、代价有多高、在何处失效，以及当二阶导数不可得时，单靠梯度能恢复多少曲率信息。在最小值附近，牛顿法快得惊人；但对神经网络而言，构造 Hessian 矩阵的代价实在太高，而且在非凸函数上，牛顿法同样容易被吸向鞍点。由此我们转向两种补救方案：拟牛顿法从连续梯度差中重建曲率，信赖域方法则将每一步限制在二次模型真正与目标函数吻合的邻域内。

<!--en:f655f1b2-->
在深度网络训练中，这些经典方法远不如一阶优化器常用，我们有必要坦诚说明原因：完整 Hessian 矩阵过于庞大而无法显式构造，小批量噪声又会破坏由梯度差构造的曲率估计。尽管如此，其核心思想在深度学习中反复重现：Adam 的逐坐标缩放扮演了牛顿逆 Hessian 的对角替身（:numref:`sec_mdl-adaptive-stochastic-methods`），而加到曲率矩阵上的阻尼项则起到与信赖域相同的稳定作用。本节最值得牢记的核心结论是牛顿法的二次收敛 :eqref:`eq_mdl-opt-newton-error`；拟牛顿法一节初读时可略过。我们沿用 :numref:`sec_mdl-gradient-based-optimization` 中的两项工具：回溯线搜索的 Armijo 条件，以及曾令梯度下降停滞于鞍点的测试函数 $\tfrac12 x^2 + \cos y$。

<!--en:5e0e312d-->
## 牛顿法

<!--en:d80462f5-->
梯度下降在当前点构造 $f$ 的线性近似。由于线性函数没有最小值，算法无法自行决定步距，只能依赖外部设定的学习率。相比之下，只要二次近似向上弯曲，它就存在唯一的最小值，从而给出由局部几何自动定出长度的一步。

<!--en:7cce7f9c-->
### 牛顿步

<!--en:90912a05-->
牛顿法让局部曲率同时决定步子的方向和长度（:numref:`subsec_gd-newton`）。记 $\mathbf{g}_k = \nabla f(\mathbf{x}_k)$，我们在 $\mathbf{x}_k$ 附近对位移 $\mathbf{p}$ 做二阶泰勒展开以近似 $f$：

<!--en:d7c7cc92-->
当 Hessian 矩阵 $\nabla^2 f(\mathbf{x}_k)$ 正定时，模型 $m_k$ 是一个严格凸的碗，存在唯一最小值，令 $\nabla m_k(\mathbf{p}) = \mathbf{g}_k + \nabla^2 f(\mathbf{x}_k)\,\mathbf{p} = \mathbf{0}$ 即可求得。解出 $\mathbf{p}$ 并移至该处即得**牛顿法**：

<!--en:fe5c3358-->
![在 $f(x) = \tfrac14 x^4 + \tfrac12 x^2$ 上从 $x_k = 1$ 出发的一步牛顿法。二次模型 $m_k$（虚线）在 $x_k$ 处与 $f$ 共享函数值、斜率和曲率，牛顿步 $p$ 移至模型的最小值点 $x_{k+1} = \tfrac12$。$f$ 的最小值点为 $x^\star = 0$。](../img/mdl-opt-newton-model.svg)

<!--en:6ac405c8-->
:numref:`fig_mdl-opt-newton-model` 展示了一维情形下的一步牛顿法。注意 :eqref:`eq_mdl-opt-newton-step` 中没有出现步长：逆 Hessian 已按各方向曲率自动重新缩放。更广泛地说，牛顿方向属于带正定矩阵 $\mathbf{P}$ 的预条件步族 $\mathbf{d} = -\mathbf{P}^{-1}\nabla f$（这里 $\mathbf{P} = \nabla^2 f$）。这类方向全都是下降方向，因为 $\nabla f^\top \mathbf{d} = -\nabla f^\top \mathbf{P}^{-1}\nabla f < 0$。事实上，牛顿方向就是用 Hessian 诱导的范数（而非欧几里得范数）衡量步长时的最速下降方向（练习 :exref:`ex_mdl-gradient-based-optimization-show-that-is-de`）。

<!--en:d5358fc2-->
在正定二次函数 $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 上，泰勒模型完全精确，因此无论条件数 $\kappa$ 多大，一步牛顿法即直达最小值：$\mathbf{x}_1 = \mathbf{x}_0 - \mathbf{A}^{-1}\mathbf{A}\mathbf{x}_0 = \mathbf{0}$。其背后有比矩阵相消更深刻的原因：牛顿法是**仿射不变**的，即它的轨迹不依赖于坐标系的选择。在任意可逆线性变量代换 $\mathbf{x} = \mathbf{T}\mathbf{y}$ 下，对 $f(\mathbf{T}\mathbf{y})$ 运行牛顿法得到的迭代点，恰好是对 $f$ 运行牛顿法所得迭代点在变换下的像。相比之下，梯度下降在任意非正交 $\mathbf{T}$ 下都会改变路径，而正交矩阵的标量倍也只是改变了等效步长（练习 :exref:`ex_mdl-gradient-based-optimization-newton-show-that-any`）。既然总能找到线性变换把任意正定二次函数变成完美球面，条件数就根本无法影响牛顿法。在牛顿法眼中，狭长的山谷不过是画在拉伸纸面上的圆碗。

<!--en:ba1c9b52-->
### 二次收敛

<!--en:33bcb181-->
对一般的非二次目标，泰勒模型只是局部近似，因此一步已不足以到达终点，但保留下来的是惊人的收敛速度。一旦迭代点进入最小值点的某个邻域，牛顿法的收敛速度远超几何收敛，而证明几乎只需用到微积分基本定理。记第 $k$ 步误差为 $\mathbf{e}_k = \mathbf{x}_k - \mathbf{x}^\star$。

<!--en:6e300e8f-->
**命题（二次收敛）**。*设 $\nabla f(\mathbf{x}^\star) = \mathbf{0}$，并假设在 $\mathbf{x}^\star$ 的某个球邻域内，Hessian 矩阵满足 $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I}$ 且 $\|\nabla^2 f(\mathbf{x}) - \nabla^2 f(\mathbf{y})\| \le L_2\|\mathbf{x} - \mathbf{y}\|$。若 $\mathbf{x}_k$ 落在该球内，则*

<!--en:191178d2-->
**证明**。简记 $\nabla^2 f_k = \nabla^2 f(\mathbf{x}_k)$。因为 $\nabla f(\mathbf{x}^\star) = \mathbf{0}$，从牛顿更新中减去 $\mathbf{x}^\star$ 得 $\mathbf{e}_{k+1} = \mathbf{e}_k - (\nabla^2 f_k)^{-1}\mathbf{g}_k = (\nabla^2 f_k)^{-1}\big[\nabla^2 f_k\,\mathbf{e}_k - (\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star))\big]$。沿从 $\mathbf{x}^\star$ 到 $\mathbf{x}_k$ 的线段应用微积分基本定理，将梯度差写作 $\int_0^1 \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\,\mathbf{e}_k\,dt$，于是方括号内化为 $\int_0^1 \big[\nabla^2 f_k - \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\big]\mathbf{e}_k\,dt$。由于 $\mathbf{x}_k$ 与 $\mathbf{x}^\star + t\mathbf{e}_k$ 相距 $(1 - t)\mathbf{e}_k$，Hessian 的 Lipschitz 条件使该积分的范数不超过 $\int_0^1 L_2(1 - t)\|\mathbf{e}_k\|^2\,dt = \tfrac{L_2}{2}\|\mathbf{e}_k\|^2$。结合 $\|(\nabla^2 f_k)^{-1}\| \le 1/\mu$ 即证毕。$\blacksquare$

<!--en:058a3289-->
为了看清 :eqref:`eq_mdl-opt-newton-error` 的威力，两边同乘 $L_2/(2\mu)$：$\tfrac{L_2}{2\mu}\|\mathbf{e}_{k+1}\| \le \big(\tfrac{L_2}{2\mu}\|\mathbf{e}_k\|\big)^2$。缩放后的误差每一步都平方！若初值小于 $1$，它会单调缩小且后续迭代点全部留在球内。一旦降到 $0.1$ 以下，便骤降至 $10^{-2}$、$10^{-4}$、$10^{-8}$，每迭代一步有效数字大致翻倍。对比之下，梯度下降在主线示例上每多得一位精度就需要大约 $1{,}150$ 步。其中的前提就写在假设里：这种二次收敛率严格是局部的，在迭代点尚未靠近 $\mathbf{x}^\star$ 之前没有任何保证。

<!--en:00daebf2-->
远离 $\mathbf{x}^\star$ 时，即便 Hessian 正定，纯牛顿步也可能过冲。标准防护措施是**阻尼**：沿牛顿方向 $\mathbf{p}_k = -(\nabla^2 f(\mathbf{x}_k))^{-1}\mathbf{g}_k$ 按 $\mathbf{x}_k + \alpha_k\mathbf{p}_k$ 更新，通过回溯选择 $\alpha_k \le 1$，直至满足 Armijo 条件 $f(\mathbf{x}_k + \alpha\mathbf{p}_k) \le f(\mathbf{x}_k) + c\,\alpha\,\mathbf{g}_k^\top\mathbf{p}_k$（这是 :numref:`sec_mdl-gradient-based-optimization` 中 Armijo 准则的一般方向形式）。在 Hessian 正定的最小值点附近，只要 $c < \tfrac12$，完整步长 $\alpha = 1$ 就会自动通过检验，因此一旦进入二次收敛阶段，阻尼不会带来任何额外开销。

<!--en:7040e56b-->
为了在代码中检验这些预测，我们在 $d = 5$ 维、$n = 200$ 个合成样本上使用 $\ell_2$ 正则化逻辑回归：

<!--en:bfbfcef0-->
其中二元标签 $y_i = \pm 1$ 抽自逻辑回归模型（此处用 $\nu$ 表示权重衰减系数，以将 $\lambda$ 留给特征值）。下面的准备代码单元还用 $4{,}000$ 步步长为 $\eta = 0.5$ 的梯度下降算出参考最优解 $\mathbf{w}^\star$；该步长安全低于 $2/L$，因为这里的 $L = \lambda_{\max}(\mathbf{X}^\top\mathbf{X})/(4n) + \nu$ 大约是 $0.4$（练习 :exref:`ex_mdl-gradient-based-optimization-smoothness-constants`）。

<!--en:8280cebb-->
现在可以直接检验两项预测。在主线二次函数 $\mathrm{diag}(1, 1000)$ 上，一步牛顿法应当取代最优固定步长梯度下降所需的 $\log 10^6/\log(1001/999) \approx 6{,}908$ 步（:numref:`subsec_mdl-momentum-acceleration`）。而在非二次的逻辑回归损失上，一旦进入局部阶段，梯度范数的指数应每步大致翻倍。

<!--en:37274c65-->
两项预测全部应验。在二次函数上，一步牛顿法就将误差清零，而最优固定步长梯度下降每步仅收缩 $0.998$，需要 $6{,}908$ 次迭代。在逻辑回归损失上，梯度范数从零点几起步，第五步即跌破 $10^{-8}$，变小后其指数每步大致翻倍。仅仅六步之后，牛顿迭代点与参考最优解的差距已缩至约 $10^{-15}$，达到参考解本身的精度。六次线性方程组求解完成了 $4{,}000$ 步梯度下降的工作。

<!--en:1313a13d-->
### 单步代价

<!--en:28ecbc48-->
遗憾的是，单看迭代步数未免美化了牛顿法。Hessian 矩阵包含 $d^2$ 个元素，求解 :eqref:`eq_mdl-opt-newton-step` 中的线性方程组每步一般需要 $O(d^3)$ 次运算。当 $d = 5$ 时这点代价微不足道，但哪怕是一个规模不算大的 $10^8$ 参数神经网络，其 Hessian 也有 $10^{16}$ 个元素，还没迈出第一步就把精确牛顿法判了死刑（:numref:`subsec_gd-newton`）。实用替代方案要么如下文拟牛顿法那样从梯度近似 Hessian，要么采用廉价的对角或结构化预条件子（:numref:`sec_mdl-adaptive-stochastic-methods`）。

<!--en:fc55be48-->
### 鞍点

<!--en:af739f3f-->
计算代价既不是牛顿法的唯一短板，也不是最有启发性的一点。因为牛顿步求解 $\nabla m_k = \mathbf{0}$，无论二次模型的驻点是最小值、最大值还是鞍点，它都会一头跳过去。回到 :numref:`sec_mdl-gradient-based-optimization` 中的函数 $f(x, y) = \tfrac12 x^2 + \cos y$，它在原点处有鞍点、在 $(0, \pi)$ 处有最小值 $-1$。从 $(0.5, 0.3)$ 出发，此时梯度为 $(0.5, -\sin 0.3) = (0.5, -0.296)$，Hessian 矩阵 $\mathrm{diag}(1, -\cos 0.3) = \mathrm{diag}(1, -0.955)$ 不定：曲面沿 $x$ 向上弯曲，沿 $y$ 向下弯曲。相比步长 $\eta = 1$ 的普通梯度步，牛顿步会朝哪个方向移动 $y$？

<!--en:22e08fab-->
牛顿法第一步将 $x$ 送到 $0$、将 $y$ 送到 $0.3 - \tan 0.3 = -0.0093$；第二步将 $y$ 送到 $2.7 \times 10^{-7}$。这里我们看到牛顿法的飞速局部收敛（此处甚至是三次收敛，因为 $y - \tan y \approx -y^3/3$）正把迭代点径直拉进 $f = 1$ 的鞍点 $(0, 0)$。相反，梯度下降把 $y$ 推向反方向，经 $0.60$、$1.16$、$2.07$、$2.95$、$3.140$ 和 $3.1416$，最终抵达 $f = -1$ 的最小值 $(0, \pi)$。更丰富的模型反而把我们带到了更差的点。因为沿 $y$ 的曲率为负，二次模型的驻点是鞍点，而牛顿法对鞍点与最小值视而不见。信赖域方法（:numref:`subsec_mdl-trust-region`）将修复这一缺陷。

<!--en:600a83e4-->
## 拟牛顿法

<!--en:ac09dcdb-->
牛顿法需要显式的二阶导数。我们能否改从已经算出的梯度中推断曲率？当梯度沿某一步剧烈变化时，目标函数在该方向上的曲率必然很大。记录这些变化的优化器就能在从不计算二阶导数的前提下，逐步拼凑出 Hessian 矩阵的模型。

<!--en:32d76912-->
### 割线法

<!--en:e901e2b9-->
在一维中，这一想法立即可行：连接最近两个梯度的弦斜率就是 $f''$ 的估计，

<!--en:cd360d48-->
这就是**割线法**，本质上是用梯度的有限差分取代牛顿步中的 $f''(x_k)$。考虑最小值点为 $\log 2 \approx 0.6931$ 的 $f(x) = e^x - 2x$，从 $x_0 = 0$ 与 $x_1 = 1$ 出发。第一条割线斜率为 $h_1 = (e - 2) - (1 - 2) = e - 1 \approx 1.718$，给出 $x_2 = 1 - (e - 2)/1.718 \approx 0.582$。此后误差依次缩小为 $1.1 \times 10^{-1}$、$1.6 \times 10^{-2}$、$9.3 \times 10^{-4}$、$7.7 \times 10^{-6}$ 和 $3.6 \times 10^{-9}$。每次误差大致等于前两次误差乘积的一半（二分之一因子来自最小值点处的 $f'''/(2f'')$），因此有效数字每步按趋近 $1.6$ 的倍率增长。这虽略慢于牛顿法的 $2$ 倍，但每步仅需一次梯度计算，无需二阶导数。在一维二次函数 $\tfrac{\lambda}{2}x^2$ 上，割线斜率精确等于 $\lambda$，从 $x_1$ 出发一步即直达最小值。

<!--en:41130dd9-->
在 $d$ 维空间中，对应的割线条件只是单个向量方程，远不足以唯一确定 $d \times d$ 矩阵：一步只能揭示单个方向上的曲率。我们需要一条有原则的规则来补全其余方向。

<!--en:84a54ba0-->
### BFGS

<!--en:84c00ad4-->
**拟牛顿法**维护逆 Hessian 的近似矩阵 $\mathbf{M}_k$，并在每步之后利用观测到的梯度变化更新它。从 $\mathbf{x}_k$ 移至 $\mathbf{x}_{k+1}$ 后，记录割线对

<!--en:f143abb1-->
在二次函数 $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 上，梯度差满足 $\mathbf{y}_k = \mathbf{A}\mathbf{s}_k$，因此真实的逆 Hessian 会把 $\mathbf{y}_k$ 映回 $\mathbf{s}_k$。我们要求更新后的近似 $\mathbf{M}_{k+1}$ 服从同一**割线方程**：

<!--en:5d315373-->
在所有满足 :eqref:`eq_mdl-opt-secant` 的对称矩阵中，**BFGS**（以 Broyden、Fletcher、Goldfarb 和 Shanno 命名）选取在适当加权 Frobenius 范数下最接近前一次估计 $\mathbf{M}_k$ 的矩阵：

<!--en:93da3cbe-->
即便不推导 :eqref:`eq_mdl-opt-bfgs`，也能一眼看懂它的工作机理（为清晰起见略去下标 $k$）。右因子 $\mathbf{I} - \gamma\mathbf{y}\mathbf{s}^\top$ 因为 $\gamma\,\mathbf{s}^\top\mathbf{y} = 1$ 而将 $\mathbf{y}$ 映为零，同时保持所有与 $\mathbf{s}$ 正交的向量不变。因此第一项擦除了 $\mathbf{M}_k$ 原先沿 $\mathbf{y}$ 方向的预测，第二项则写入新的观测：$\mathbf{M}_{k+1}\mathbf{y} = \gamma\,\mathbf{s}\,(\mathbf{s}^\top\mathbf{y}) = \mathbf{s}$，恰好满足割线方程。

<!--en:b0eff1b1-->
同样重要的是，该更新保持正定性，从而确保下一步的搜索方向 $-\mathbf{M}_{k+1}\nabla f(\mathbf{x}_{k+1})$ 仍是下降方向。对任意非零向量 $\mathbf{z}$，令 $\mathbf{w} = (\mathbf{I} - \gamma\mathbf{y}\mathbf{s}^\top)\mathbf{z}$，则 $\mathbf{z}^\top\mathbf{M}_{k+1}\mathbf{z} = \mathbf{w}^\top\mathbf{M}_k\mathbf{w} + \gamma(\mathbf{s}^\top\mathbf{z})^2$。当 $\mathbf{M}_k \succ 0$ 且 $\gamma > 0$ 时，两项均非负且不可能同时为零：$\mathbf{w} = \mathbf{0}$ 迫使 $\mathbf{z} = \gamma(\mathbf{s}^\top\mathbf{z})\,\mathbf{y}$，这就要求 $\mathbf{s}^\top\mathbf{z} \neq 0$。要求 $\gamma > 0$ 即是**曲率条件** $\mathbf{y}_k^\top\mathbf{s}_k > 0$，含义是方向斜率沿该步有所增大。它在任意严格凸目标上自动成立；在一般目标上，线搜索通过称为 Wolfe 条件的第二重检验来强制满足它 :cite:`Nocedal.Wright.2006`。

<!--en:96d48c84-->
割线对能多快重建真实曲率？我们在二维二次函数 $\mathrm{diag}(1, 10)$ 上从 $(1, 1)$ 出发运行 BFGS，初始化 $\mathbf{M}_0 = \mathbf{I}$ 并使用精确线搜索 $\alpha = -\mathbf{g}^\top\mathbf{p}/(\mathbf{p}^\top\mathbf{A}\mathbf{p})$，观察每一步之后的 $\mathbf{x}$ 和 $\mathbf{M}$。

<!--en:cd58327d-->
仅仅一步之后，$\mathbf{M}_1 \approx \mathrm{diag}(1.009, 0.100)$ 在刚刚探测过的陡峭方向上就已经非常接近 $\mathbf{A}^{-1}$。第二步之后，在浮点舍入精度内已有 $\mathbf{M}_2 = \mathbf{A}^{-1}$ 且 $\mathbf{x}_2 = \mathbf{0}$。这一二维现象干净地推广到一般维数：在任意 $d$ 维正定二次函数配合精确线搜索时，后续更新都会保留先前满足的每一条割线方程，各步彼此 $\mathbf{A}$-共轭（对 $i \neq j$ 有 $\mathbf{s}_i^\top\mathbf{A}\mathbf{s}_j = 0$）。经过 $d$ 步后即有 $\mathbf{M}_d\mathbf{A} = \mathbf{I}$，BFGS 抵达精确最小值（练习 :exref:`ex_mdl-gradient-based-optimization-bfgs-quadratic`）。

<!--en:ffc8f0b3-->
然而，有限步终止仅适用于配精确线搜索的二次函数，不可当作一般保证。在非二次目标上，线搜索并不精确，真实 Hessian 随步数变化，而且随机梯度会污染 $\mathbf{y}_k$：两个小批量梯度之差往往由采样噪声而非曲率主导。此外，完整 BFGS 仍需存储稠密的 $d \times d$ 矩阵。**L-BFGS** 仅保留最近 $m$ 个割线对，以 $O(md)$ 时间和内存施加对应的逆 Hessian 近似（缩放单位阵加上秩不超过 $2m$ 的修正），避开了这一内存开销 :cite:`Liu.Nocedal.1989`。它在确定性中等规模问题上表现极佳，但在新鲜小批量噪声导致梯度差不可靠时依然力不从心。

<!--en:7422edf9-->
## 信赖域

<!--en:68dacd73-->
牛顿法在 $(0.5, 0.3)$ 处误入歧途，是因为它在整个空间上盲目信任局部二次模型。那个模型仅由单点导数构造，只在近邻内才准确反映 $f$。信赖域方法把这一局限落到实处：它保留完整的曲率信息（包括负曲率方向），但把每一步限制在模型可信的区域内。

<!--en:241c8585-->
### 子问题

<!--en:1764bdfd-->
在 $(0.5, 0.3)$ 处，$\tfrac12 x^2 + \cos y$ 的二次模型沿 $y$ 方向的曲率为 $-0.955$。由于它向下无界弯曲，求其无约束最小值毫无意义。**信赖域方法**改为在半径为 $\Delta_k$ 的球内最小化二次模型，该半径刻画了我们相信近似成立的范围：

<!--en:304c8522-->
这里 $\mathbf{B}_k$ 既可以是精确 Hessian，也可以是其对称近似。将 $\mathbf{p}$ 限制在闭球内保证了即便 $\mathbf{B}_k$ 存在负特征值，最小值点也必然存在——因为连续函数在紧集上必取最小值。更妙的是，这一约束问题的精确解拥有简洁的刻画。

<!--en:30837a6e-->
**命题（子问题的解）**。*满足 $\|\mathbf{p}\| \le \Delta$ 的步长 $\mathbf{p}$ 求解 :eqref:`eq_mdl-opt-trust-region` 当且仅当存在 $\tau \ge 0$ 使得*

<!--en:ec7fd0da-->
该结论即 :citet:`Nocedal.Wright.2006` 的定理 4.1；练习 :exref:`ex_mdl-gradient-based-optimization-trust-region-saddle` 证明了这些条件的充分性。从几何上看，信赖域给 $\mathbf{B}$ 的每个特征值加上统一的平移 $\tau$，恰好足以使平移后的二次模型变为凸函数。由此出现两种情况：当 $\mathbf{B}$ 正定且无约束牛顿步已经落在球内时，取 $\tau = 0$ 并直接走牛顿步；否则解必落在球面边界 $\|\mathbf{p}\| = \Delta$ 上，且 $\tau$ 是标量方程 $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$ 在 $\tau > -\lambda_{\min}(\mathbf{B})$ 上的根——在该区间内左端随 $\tau$ 增大而严格递减。

<!--en:004edda7-->
这一标量方程仅在退化的*困难情形*下无根，即 $\mathbf{g}$ 与 $\mathbf{B}$ 最小特征值对应的特征向量正交时（练习 :exref:`ex_mdl-gradient-based-optimization-trust-region-saddle` 的 (d) 小题将探讨这一情形）。正如 :numref:`sec_mdl-constrained-optimization-duality` 所揭示的，平移量 $\tau$ 正是施加约束 $\tfrac12\|\mathbf{p}\|^2 \le \tfrac12\Delta^2$ 的拉格朗日乘子。

<!--en:4b290ee5-->
在迭代之间，半径 $\Delta_k$ 根据模型对 $f$ 实际下降量的预测准确度动态调整。解出 :eqref:`eq_mdl-opt-trust-region` 后，计算实际下降量与预测下降量之比：

<!--en:eada3770-->
比值接近 $1$ 说明二次模型与目标函数吻合良好。在下面的实现中，只要 $r_k > 0.1$ 就接受该步；同时独立地，当 $r_k < \tfrac14$ 时将半径缩为 $\Delta \leftarrow \Delta/4$，而当 $r_k > \tfrac34$ 且步长触及边界 $\|\mathbf{p}_k\| = \Delta_k$ 时将半径翻倍。

<!--en:0cb55930-->
### 鞍点处的信赖域步

<!--en:e8888092-->
我们在 $(0.5, 0.3)$ 处取 $\Delta = 0.5$ 手工算一步信赖域更新。此处 $\mathbf{g} = (0.5, -0.296)$，$\mathbf{B} = \mathrm{diag}(1, -0.955)$。使 $\mathbf{B} + \tau\mathbf{I}$ 半正定要求 $\tau \ge 0.955$，因此不可能取 $\tau = 0$，步长必落在球边界上。最优性方程组给出 $(1 + \tau)p_1 = -0.5$ 与 $(\tau - 0.955)p_2 = 0.296$，附带约束 $p_1^2 + p_2^2 = 0.25$，解得 $\tau \approx 1.60$、$\mathbf{p} \approx (-0.19, 0.46)$。移至 $(0.31, 0.76)$ 后，$f$ 从 $1.080$ 降至 $0.771$。因为模型预测下降 $0.316$ 而实际下降 $0.309$，比值 $r = 0.98$，于是接受该步并将半径翻倍。关键在于，信赖域步沿着模型下降的负曲率方向*远离*鞍点，而无约束牛顿步 $(-0.5, -0.31)$ 却径直冲向鞍点。

<!--en:c3ed8ad5-->
为了观察该子问题在多步迭代中的走势，我们先实现 `tr_step(g, B, Delta)`：当 $\mathbf{B} \succ \mathbf{0}$ 且 $\|\mathbf{B}^{-1}\mathbf{g}\| \le \Delta$ 时直接返回无约束牛顿步，否则对 $\tau$ 二分查找直至 $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$：

<!--en:d307f7bd-->
现在从 $\mathbf{x} = (0.5, 0.3)$、$\Delta = 0.5$ 出发，在 $f_s$ 上运行六步信赖域迭代，每步打印迭代点、目标值、步长范数 $\|\mathbf{p}\|$、平移量 $\tau$、吻合比 $r$ 及半径 $\Delta$：

<!--en:11ee997e-->
第一行与我们的手工计算完全一致。半径从 $0.5$ 翻倍至 $1$ 再翻倍至 $2$，第三步（比值 $0.41$）被接受且半径不变。到第三个迭代点 $(0.18, 1.75)$ 时，算法已进入 Hessian 正定的吸引盆。从下一步起，无约束牛顿步已能装入信赖域球内（$\tau = 0$），方法无缝切换为牛顿法并二次收敛到 $f = -1$ 的最小值 $(0, \pi)$。六步即告完成；:numref:`fig_mdl-opt-trust-region-saddle` 对比了两条轨迹。

<!--en:e65c793e-->
![牛顿法与信赖域方法在 $\tfrac12 x^2 + \cos y$ 上从 $(0.5,0.3)$ 出发的对比，此处 Hessian 为 $\mathrm{diag}(1,-0.96)$。(a) 局部二次模型呈马鞍面：牛顿步跳向其驻点，而在半径 $\Delta = 0.5$ 的球内最小化模型则沿负曲率方向远离鞍点。(b) 牛顿法二次收敛到 $f = 1$ 的鞍点 $(0,0)$，而信赖域方法（图中绘出初始半径）随着半径经 $0.5, 1, 2$ 扩张，六步抵达 $f = -1$ 的最小值 $(0,\pi)$。](../img/mdl-opt-trust-region-saddle.svg)

<!--en:03fa4ae5-->
精确求解信赖域子问题需要对每个试探 $\tau$ 分解 $\mathbf{B}_k + \tau\mathbf{I}$。大规模实现改为使用 Hessian–向量积近似求解，每次运算开销与单次梯度计算相当（:numref:`sec_mdl-matrix-calculus-autodiff`）。即便有了这一加速，BFGS 与信赖域方法在庞大且含噪的深度学习目标上仍无法取代随机梯度下降。

<!--en:9d50f73c-->
$\tfrac12 x^2 + \cos y$ 的鞍点已经绊倒了两种优化器：梯度下降从直线 $y = 0$ 上出发会停滞在那里，牛顿法从一般起点出发则会径直撞进去。信赖域方法虽然成功逃脱，却必须反复拿局部模型与真实目标核对。不过，存在一大类函数完全无需这些防备：它们没有鞍点，没有虚假极小盆地，每个驻点都是全局最小值。识别这类函数正是 :numref:`sec_mdl-convexity` 的主题。

<!--en:30ac03ff-->
## 小结

<!--en:0300390b-->
牛顿法在每次迭代中最小化 $f$ 的局部二次模型。无论条件数多大，它都能一步求解任意正定二次函数；在 Hessian 正定且 Lipschitz 连续的最小值点附近，每步都将误差平方。但这种速度伴随两大障碍：每步需要 $O(d^2)$ 内存与 $O(d^3)$ 运算，远非神经网络所能承受；并且无约束步长会被鞍点像被最小值一样强烈吸引。BFGS 通过历史步长差与梯度差重建逆 Hessian，无需显式二阶导数，在 $d$ 维二次函数上 $d$ 步即可完全恢复。信赖域方法则把每一步限制在球内，比较 $f$ 的预测下降量与实际下降量并据此缩放球半径，使任意二次模型都能安全使用。

<!--en:2294243a-->
## 练习

<!--en:0cf47e1b-->
1. **重参数化与预条件**。设 $\mathbf{T}$ 为可逆矩阵，$h(\mathbf{y}) = f(\mathbf{T}\mathbf{y})$，从而 $\mathbf{x} = \mathbf{T}\mathbf{y}$ 是一次坐标变换。
    1. 用 $f$ 的导数表示 $\nabla h$ 与 $\nabla^2 h$。证明从 $\mathbf{y}_0 = \mathbf{T}^{-1}\mathbf{x}_0$ 出发对 $h$ 运行牛顿迭代 :eqref:`eq_mdl-opt-newton-step` 满足 $\mathbf{y}_k = \mathbf{T}^{-1}\mathbf{x}_k$，其中 $\mathbf{x}_k$ 是对 $f$ 的牛顿迭代点。
    1. 对 $h$ 以步长 $\eta$ 运行梯度下降，再通过 $\mathbf{x}_k = \mathbf{T}\mathbf{y}_k$ 映回原空间。证明映回后的迭代点满足 $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \mathbf{P}^{-1} \nabla f(\mathbf{x}_k)$（$\mathbf{P}$ 为正定矩阵），并求出 $\mathbf{P}$。由练习 :exref:`ex_mdl-gradient-based-optimization-show-that-is-de`b 可知，该方向是 $\|\cdot\|_{\mathbf{P}}$ 范数下的最速下降方向。在坐标 $\mathbf{y}$ 中 $\|\mathbf{x}\|_{\mathbf{P}}$ 是什么？
    1. 对 $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top \mathbf{A}\,\mathbf{x}$（$\mathbf{A} = \mathrm{diag}(1, 1000)$，即牛顿法小节中的 $\kappa = 1000$ 二次函数），找一个对角矩阵 $\mathbf{T}$，使得在 $h$ 上以 $\eta = 1$ 运行梯度下降一步即可到达最小值。对一般正定矩阵 $\mathbf{A}$，构造这样的 $\mathbf{T}$ 需要什么？
   :exlabel:`ex_mdl-gradient-based-optimization-newton-show-that-any`

<!--en:69a8e86d-->
1. [code] **二次函数上的 BFGS**。● 设 $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x} - \mathbf{b}^\top\mathbf{x}$（$\mathbf{A}$ 正定），从 $\mathbf{M}_0 = \mathbf{I}$ 出发配精确线搜索运行 BFGS :eqref:`eq_mdl-opt-bfgs`。
    1. 证明沿 $\mathbf{p}_k$ 的精确线搜索给出 $\nabla f(\mathbf{x}_{k+1})^\top\mathbf{p}_k = 0$，且 $\mathbf{y}_k = \mathbf{A}\mathbf{s}_k$。
    1. 证明遗传性质：若对所有 $j < k$ 均有 $\mathbf{M}_k\mathbf{y}_j = \mathbf{s}_j$，且步长 $\mathbf{s}_0, \ldots, \mathbf{s}_{k-1}$、$\mathbf{s}_k$ 彼此 $\mathbf{A}$-共轭，则对所有 $j \le k$ 均有 $\mathbf{M}_{k+1}\mathbf{y}_j = \mathbf{s}_j$。（提示：对 $j < k$ 有 $\mathbf{s}_j^\top\mathbf{y}_k = \mathbf{s}_j^\top\mathbf{A}\mathbf{s}_k = 0$。）由此推出经过 $d$ 个线性无关的步后有 $\mathbf{M}_d\mathbf{A} = \mathbf{I}$。
    1. 在 $d = 6$ 维、特征值从 $1$ 到 $1000$ 的随机旋转二次函数上运行正文中的 BFGS 循环。每步打印 $\max_{j \le k}\|\mathbf{M}_{k+1}\mathbf{y}_j - \mathbf{s}_j\|$，确认它保持在舍入误差量级且 $\mathbf{M}_6 = \mathbf{A}^{-1}$。在消耗同样六次梯度计算后，取最优固定步长的梯度下降离最小值还有多远？
    1. 对称秩一更新 $\mathbf{M}_{k+1} = \mathbf{M}_k + \frac{(\mathbf{s} - \mathbf{M}_k\mathbf{y})(\mathbf{s} - \mathbf{M}_k\mathbf{y})^\top}{(\mathbf{s} - \mathbf{M}_k\mathbf{y})^\top\mathbf{y}}$ 同样满足割线方程。举一个 $2 \times 2$ 反例说明即便 $\mathbf{y}^\top\mathbf{s} > 0$ 它也未必保持正定，并指出正文中的两项检验哪一项对它失效。
   :exlabel:`ex_mdl-gradient-based-optimization-bfgs-quadratic`

<!--en:d83e27a0-->
1. [code] **鞍点处的信赖域**。● 考虑模型 $m(\mathbf{p}) = \mathbf{g}^\top\mathbf{p} + \tfrac12\mathbf{p}^\top\mathbf{B}\mathbf{p}$，其中 $\mathbf{B} = \mathrm{diag}(1, -1)$、$\mathbf{g} = (\tfrac12, -\tfrac{3}{10})$。
    1. 证明 $m$ 在 $\mathbb{R}^2$ 上无下界，且牛顿点 $-\mathbf{B}^{-1}\mathbf{g} = (-\tfrac12, -\tfrac{3}{10})$ 是 $m$ 的鞍点而非最小值点。
    1. 证明子问题命题中条件的充分性：若 $(\mathbf{B} + \tau\mathbf{I})\mathbf{p} = -\mathbf{g}$，且 $\tau \ge 0$、$\mathbf{B} + \tau\mathbf{I} \succeq \mathbf{0}$、$\tau(\Delta - \|\mathbf{p}\|) = 0$，则对任意 $\|\mathbf{q}\| \le \Delta$ 均有 $m(\mathbf{q}) \ge m(\mathbf{p}) + \tfrac{\tau}{2}(\|\mathbf{p}\|^2 - \|\mathbf{q}\|^2) \ge m(\mathbf{p})$。（提示：在 $\mathbf{p}$ 处展开 $m(\mathbf{q}) - m(\mathbf{p})$ 并利用 $\mathbf{g} = -(\mathbf{B} + \tau\mathbf{I})\mathbf{p}$。）
    1. 取 $\Delta = \tfrac12$，对 $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$ 二分求 $\tau \ge 1$（结果为 $\tau \approx 1.65$，$\mathbf{p} \approx (-0.19, 0.46)$），并验证该步增大了负曲率对应的坐标，而牛顿步却减小了它。
    1. 将 $\mathbf{g}$ 替换为 $(\tfrac12, 0)$。证明对所有 $\tau > 1$ 均有 $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \tfrac12/(1 + \tau) \le \tfrac14$，因此边界方程在 $\tau > 1$ 上无解。直接求出球上的最小值点（对应 $\tau = 1$ 与 $p_2 = \pm\sqrt{\Delta^2 - p_1^2}$），并用一句话解释当梯度看不见某个负曲率方向时，信赖域球会如何处理它。
   :exlabel:`ex_mdl-gradient-based-optimization-trust-region-saddle`

<!--en:72a34797-->
[讨论](https://d2l.discourse.group/t/36879)

<!--en:171a968a-->
曲率方法：牛顿法、拟牛顿法与信赖域<br>**牛顿步 · 仿射不变性 · 二次收敛 · BFGS · 信赖域子问题**

<!--en:3cdc8bb0-->
::: {.slide title="顺应曲率与建模曲率"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:2d402d5c-->
在 $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ 上从 $(1, 1)$ 出发，建模曲率彻底改写了迭代步数：

<!--en:46a3c113-->
- **梯度下降（$6{,}908$ 步）**：只使用单一标量上限 $L = 1000$，陡峭轴锁死 $\eta < 2/L$，平缓轴缓慢爬行。

<!--en:0db2f273-->
- **重球动量（$315$ 步）**：利用 $\mu = 1, L = 1000$ 将各模态衰减率齐平至 $\sqrt{\kappa}$。

<!--en:ead6e19d-->
- **牛顿法（$1$ 步）**：利用完整 Hessian $\nabla^2 f = \mathrm{diag}(1, 1000)$ 按精确曲率缩放每个坐标。

<!--en:b06b5fe4-->
::: {.slide title="二阶泰勒模型与牛顿步"}

<!--en:e5b15e13-->
[牛顿法]{.kicker}

<!--en:073b4e08-->
**牛顿法**最小化 $\mathbf{x}_k$ 处的局部二次泰勒近似 $m_k(\mathbf{p})$：

<!--en:8e8c69f3-->
- **唯一碗底最小值**：当 $\nabla^2 f(\mathbf{x}_k) \succ \mathbf{0}$ 时，令 $\nabla m_k(\mathbf{p}) = \mathbf{0}$ 得 $\mathbf{x}_{k+1} = \mathbf{x}_k - (\nabla^2 f(\mathbf{x}_k))^{-1}\nabla f(\mathbf{x}_k)$。

<!--en:166bbdf5-->
- **自然单位步长**：逆 Hessian 自动决定步子的方向与物理尺度（$\eta = 1$）。

<!--en:e55b00e6-->
::: {.slide title="预条件最速下降与几何"}

<!--en:e5b15e13-2-->
[牛顿法]{.kicker}

<!--en:0e7a74c4-->
对任意对称正定预条件子 $\mathbf{P} \succ \mathbf{0}$，步长 $\mathbf{d} = -\mathbf{P}^{-1}\nabla f(\mathbf{x})$ 是马氏范数 $\|\mathbf{d}\|_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P}\mathbf{d}}$ 下的最速下降：

<!--en:40cefbac-->
- **统一各优化器族**：$\mathbf{P} = \mathbf{I}$ 对应 GD；对角 $\mathbf{P}$ 对应 AdaGrad/Adam；$\mathbf{P} = \nabla^2 f(\mathbf{x}_k)$ 对应牛顿法。

<!--en:a8ecd584-->
::: {.slide title="仿射不变性消除条件数影响"}

<!--en:e5b15e13-3-->
[牛顿法]{.kicker}

<!--en:40d8837e-->
在任意可逆坐标变换 $\mathbf{x} = \mathbf{T}\mathbf{y}$（$h(\mathbf{y}) = f(\mathbf{T}\mathbf{y})$）下，梯度与 Hessian 按 $\nabla h = \mathbf{T}^\top \nabla f$ 和 $\nabla^2 h = \mathbf{T}^\top \nabla^2 f\,\mathbf{T}$ 变换，因此：

<!--en:92314ebd-->
- **完全 $\kappa$ 不变性**：因为 $\mathbf{T} = \mathbf{A}^{-1/2}$ 可将任意狭长二次山谷 $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 映射为各向同性球面（$\kappa = 1$），牛顿轨迹完全不受条件数影响。

<!--en:0fe5252c-->
::: {.slide title="局部二次收敛：误差分解"}

<!--en:92320639-->
[收敛证明]{.kicker}

<!--en:ff9d50c3-->
在满足 $\nabla f(\mathbf{x}^\star) = \mathbf{0}$ 的非二次最小值 $\mathbf{x}^\star$ 附近，误差 $\mathbf{e}_k = \mathbf{x}_k - \mathbf{x}^\star$ 收缩得多快？

<!--en:7b2701b3-->
- **步骤 1：借 $\mathbf{x}_k$ 处的 Hessian 表示新误差**：从牛顿更新减去 $\mathbf{x}^\star$ 并提出 $(\nabla^2 f_k)^{-1}$：
  $$\mathbf{e}_{k+1} = \mathbf{e}_k - (\nabla^2 f_k)^{-1}\mathbf{g}_k = (\nabla^2 f_k)^{-1}\Big[\nabla^2 f_k\,\mathbf{e}_k - \big(\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star)\big)\Big]$$

<!--en:ea1e47b4-->
- **步骤 2：应用微积分基本定理**：将梯度差写为 Hessian 沿线段 $\mathbf{x}^\star + t\mathbf{e}_k$ 的积分：
  $$\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star) = \int_0^1 \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\,\mathbf{e}_k\,dt$$

<!--en:0d5d7ed3-->
- **步骤 3：合并进同一积分**：方括号内残差为 $\int_0^1 \big[\nabla^2 f(\mathbf{x}_k) - \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\big]\mathbf{e}_k\,dt$。

<!--en:dd09816c-->
::: {.slide title="局部二次收敛：有效数字翻倍"}

<!--en:92320639-2-->
[收敛证明]{.kicker}

<!--en:8b88cef0-->
当 $\mathbf{x}^\star$ 附近满足 $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I}$ 且 $\nabla^2 f$ 为 $L_2$-Lipschitz 时，积分残差不超过 $\tfrac{L_2}{2}\|\mathbf{e}_k\|^2$：

<!--en:d82b1cf1-->
- **有效数字翻倍**：一旦缩放误差 $\frac{L_2}{2\mu}\|\mathbf{e}_k\| < 10^{-1}$，每一步牛顿法都会将误差平方（$10^{-1} \to 10^{-2} \to 10^{-4} \to 10^{-8} \to 10^{-16}$）。

<!--en:6597604e-->
- **阻尼牛顿法**：远离 $\mathbf{x}^\star$ 时，沿 $\mathbf{p}_k$ 做 Armijo 回溯确保下降，靠近 $\mathbf{x}^\star$ 时自动接受 $\alpha_k = 1$。

<!--en:d6437345-->
::: {.slide title="狭谷与逻辑回归损失上的牛顿法"}

<!--en:63718f6d-->
[实验验证]{.kicker}

<!--en:0451e1a4-->
我们在 $\kappa = 1000$ 的二次函数 $\mathrm{diag}(1, 1000)$ 与 $\ell_2$ 正则化逻辑回归（$n = 200$ 样本，$d = 5$ 权重，$\nu = 0.1$）上测试牛顿法：

<!--en:09fd8e35-->
- 在 $\kappa = 1000$ 狭谷上，$1$ 步牛顿法替代了 $6{,}908$ 步梯度下降。

<!--en:df6d91a3-->
- 在非二次逻辑回归损失上，$\|\nabla f\|$ 每步平方衰减（$10^{-1}$ $\to$ $10^{-2}$ $\to$ $10^{-3}$ $\to$ $10^{-6}$ $\to$ $10^{-11}$ $\to$ $10^{-17}$），$6$ 次线性求解追平 $4{,}000$ 步梯度下降。

<!--en:9313d397-->
::: {.slide title="为何精确牛顿法在深度学习规模下失效"}

<!--en:bd602953-->
[计算代价]{.kicker}

<!--en:fe17f1b1-->
- **平方显存与立方计算**：存储 $\nabla^2 f(\mathbf{x}_k)$ 需 $O(d^2)$ 内存，求解 $(\nabla^2 f_k)\mathbf{p}_k = -\mathbf{g}_k$ 每步需 $O(d^3)$ FLOPs。

<!--en:99761b6d-->
- **规模之墙**：$d = 10^4$ 的线性层尚可承受（$400\text{ MB}$），但 $d = 10^8$ 的 ConvNet/ViT 需要 $40\text{ PB}$，$d = 10^{11}$ 的 LLM 需要 $10^{33}\text{ FLOPs}$。

<!--en:f41441c1-->
- **补救方案**：低内存拟牛顿更新（L-BFGS）与对角/Kronecker 预条件子。

<!--en:4c7e7f6a-->
::: {.slide title="非凸曲面上的鞍点吸引"}

<!--en:4585c242-->
[非凸陷阱]{.kicker}

<!--en:c1828f25-->
因为牛顿法直接跳向 $\nabla m_k(\mathbf{p}) = \mathbf{0}$，只要 $\nabla^2 f$ 含负特征值，它就会被鞍点和极大值吸引：

<!--en:9852ee79-->
- **反向更新**：在 $f(x,y) = \tfrac12 x^2 + \cos y$ 的 $(0.5, 0.3)$ 处，用 $f_{yy} = -\cos y < 0$ 去除 $-\sin y$ 翻转了更新符号，把牛顿法拉上坡进入鞍点 $(0, 0)$。

<!--en:89279411-->
::: {.slide title="鞍点附近的牛顿法与梯度下降"}

<!--en:4585c242-2-->
[非凸陷阱]{.kicker}

<!--en:561ee039-->
在 $f(x, y) = \tfrac12 x^2 + \cos y$ 上同时从 $(0.5, 0.3)$ 启动两种方法，展示了更丰富的局部模型如何反而收敛到更差驻点：

<!--en:a6534960-->
牛顿法三步便被吸入 $f = 1$ 的鞍点 $(0, 0)$，而梯度下降（$\eta = 1$）沿负梯度一路下坡，抵达 $f = -1$ 的全局最小值 $(0, \pi)$。

<!--en:96f4d0c5-->
::: {.slide title="从梯度推断曲率：割线法"}

<!--en:0666593d-->
[拟牛顿法]{.kicker}

<!--en:8d95ab26-->
在一维中，**割线法**用最近两个梯度估计 $f''(x_k)$：

<!--en:5edd0033-->
- **超线性收敛**：误差满足 $e_{k+1} \approx C e_k e_{k-1}$，仅用一阶导数就能每步将有效数字乘以黄金比例 $\approx 1.618$。

<!--en:cc0e7763-->
::: {.slide title="多维割线方程与 BFGS"}

<!--en:0666593d-2-->
[拟牛顿法]{.kicker}

<!--en:bd38ed44-->
在 $d$ 维中，**拟牛顿法**维护逆 Hessian 的对称正定近似 $\mathbf{M}_k \approx (\nabla^2 f(\mathbf{x}_k))^{-1}$，并根据观测到的位移与梯度差更新它：

<!--en:d1377c59-->
- **割线方程**：在二次函数 $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 上有 $\mathbf{y}_k = \mathbf{A}\mathbf{s}_k$，因此要求 $\mathbf{M}_{k+1}$ 将 $\mathbf{y}_k$ 映回 $\mathbf{s}_k$：
  $$\mathbf{M}_{k+1}\,\mathbf{y}_k = \mathbf{s}_k$$

<!--en:b4415e0d-->
- **BFGS 更新**：由于 $d$ 个方程无法唯一确定 $d \times d$ 对称矩阵，**BFGS** 选取满足 $\mathbf{M}_{k+1}\mathbf{y}_k = \mathbf{s}_k$ 且在加权 Frobenius 范数下最接近 $\mathbf{M}_k$ 的对称矩阵：
  $$\mathbf{M}_{k+1} = \big(\mathbf{I} - \gamma_k\mathbf{s}_k\mathbf{y}_k^\top\big)\,\mathbf{M}_k\,\big(\mathbf{I} - \gamma_k\mathbf{y}_k\mathbf{s}_k^\top\big) + \gamma_k\mathbf{s}_k\mathbf{s}_k^\top, \qquad \gamma_k = \frac{1}{\mathbf{y}_k^\top \mathbf{s}_k}$$

<!--en:03b83d92-->
::: {.slide title="BFGS 如何保持正定性"}

<!--en:0666593d-3-->
[拟牛顿法]{.kicker}

<!--en:d7345a7e-->
令 $\mathbf{w} = (\mathbf{I} - \gamma_k\mathbf{y}_k\mathbf{s}_k^\top)\mathbf{z}$ 且 $\gamma_k = 1/(\mathbf{y}_k^\top\mathbf{s}_k)$，BFGS 的二次型为：

<!--en:cd00b45e-->
- **擦除再写入**：$(\mathbf{I} - \gamma_k\mathbf{y}_k\mathbf{s}_k^\top)$ 将 $\mathbf{y}_k$ 置零，$+\gamma_k\mathbf{s}_k\mathbf{s}_k^\top$ 写入 $\mathbf{M}_{k+1}\mathbf{y}_k = \mathbf{s}_k$。

<!--en:b9af28c9-->
- **曲率条件**：只要 $\mathbf{M}_k \succ \mathbf{0}$ 且 $\mathbf{y}_k^\top\mathbf{s}_k > 0$（由 Wolfe 线搜索保证），必有 $\mathbf{M}_{k+1} \succ \mathbf{0}$。

<!--en:fd7c2ef7-->
::: {.slide title="BFGS 在 d 步内恢复精确逆 Hessian"}

<!--en:0666593d-4-->
[拟牛顿法]{.kicker}

<!--en:cc93c9a1-->
在 $\mathbf{A} = \mathrm{diag}(1, 10)$ 上从 $(1, 1)$ 出发、取 $\mathbf{M}_0 = \mathbf{I}$ 与精确线搜索，BFGS 第 1 步探测陡峭方向，第 $d = 2$ 步即精确恢复 $\mathbf{A}^{-1} = \mathrm{diag}(1, 0.1)$：

<!--en:85c20af9-->
- **高维 $d$ 下的 L-BFGS**：存储稠密 $d \times d$ 矩阵 $\mathbf{M}_k$ 仍需 $O(d^2)$ 内存。**L-BFGS** 只保留最近 $m$ 组 $\{(\mathbf{s}_j, \mathbf{y}_j)\}$，以 $O(md)$ 时间和内存计算 $\mathbf{M}_k\mathbf{g}_k$——非常适合确定性问题，但易受 $\mathbf{y}_k$ 中小批量噪声干扰。

<!--en:7ec0f921-->
::: {.slide title="信赖域方法：限制模型半径"}

<!--en:7e615035-->
[信赖域]{.kicker}

<!--en:780aac47-->
牛顿法撞进 $\tfrac12 x^2 + \cos y$ 的鞍点，是因为它在整个 $\mathbb{R}^d$ 上信任局部泰勒近似。**信赖域方法**保留完整二次模型（含负曲率方向），同时将步长 $\mathbf{p}$ 限制在半径为 $\Delta_k$ 的球内：

<!--en:64d48c32-->
- **始终适定**：闭球 $\{\mathbf{p} : \|\mathbf{p}\| \le \Delta_k\}$ 紧致且 $m_k$ 连续，因此即便 $\mathbf{B}_k = \nabla^2 f(\mathbf{x}_k)$ 不定或负定，子问题也必存在全局最小值。

<!--en:7321c6b9-->
- **逃离鞍点**：沿 $\mathbf{B}_k$ 任一负特征值特征向量方向，二次模型向下弯曲，因此在球内最小化 $m_k$ 会自动将 $\mathbf{p}$ 一路推向边界 $\|\mathbf{p}\| = \Delta_k$、远离鞍点。

<!--en:1c175282-->
::: {.slide title="信赖域球的最优性条件"}

<!--en:7e615035-2-->
[信赖域]{.kicker}

<!--en:f761d83d-->
向量 $\|\mathbf{p}\| \le \Delta$ 在球内全局最小化 $m_k(\mathbf{p})$ 当且仅当存在 $\tau \ge 0$ 满足：

<!--en:e254b72c-->
- **球内解（$\tau = 0$）**：当 $\mathbf{B} \succ \mathbf{0}$ 且 $\|\mathbf{B}^{-1}\mathbf{g}\| \le \Delta$ 时，直接走纯牛顿步。

<!--en:88b4d0f1-->
- **边界解（$\tau > -\lambda_{\min}(\mathbf{B})$）**：将所有特征值上移直至 $\mathbf{B} + \tau\mathbf{I} \succ \mathbf{0}$ 且 $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$，翻转负曲率方向以逃离鞍点。

<!--en:2b44a7b4-->
::: {.slide title="用信赖域步逃离鞍点"}

<!--en:7e615035-3-->
[信赖域]{.kicker}

<!--en:8d156676-->
我们在 $f(x,y) = \tfrac12 x^2 + \cos y$ 的 $\mathbf{x}_0 = (0.5, 0.3)$ 处取半径 $\Delta = 0.5$ 手工求解信赖域子问题：

<!--en:d5e5b3dc-->
- **局部导数**：$\mathbf{g} = (0.5, -0.296)$，$\mathbf{B} = \mathrm{diag}(1, -0.955)$。

<!--en:f8fa9537-->
- **正定阈值**：要求 $\mathbf{B} + \tau\mathbf{I} = \mathrm{diag}(1 + \tau,\, \tau - 0.955) \succeq \mathbf{0}$ 迫使 $\tau \ge 0.955 > 0$，因此步长必落在边界 $\|\mathbf{p}\| = 0.5$ 上。

<!--en:80912560-->
- **边界方程组**：在 $p_1^2 + p_2^2 = 0.25$ 约束下解 $(1 + \tau)p_1 = -0.5$ 与 $(\tau - 0.955)p_2 = 0.296$：
  $$\tau \approx 1.60, \qquad \mathbf{p} \approx (-0.19,\, +0.46), \qquad \mathbf{x}_1 = \mathbf{x}_0 + \mathbf{p} \approx (0.31,\, 0.76)$$

<!--en:72787237-->
- **与牛顿法对比**：无约束牛顿步 $(-0.5, -0.31)$ 冲*向*鞍点 $(0, 0)$，而平移矩阵 $(\mathbf{B} + \tau\mathbf{I}) \succ \mathbf{0}$ 翻转了 $p_2$ 的符号，步子*远离*鞍点，将 $f$ 从 $1.080$ 降至 $0.771$。

<!--en:d23d7de4-->
::: {.slide title="基于吻合比的自适应半径控制"}

<!--en:7e615035-4-->
[信赖域]{.kicker}

<!--en:1124b561-->
算出候选步 $\mathbf{p}_k$ 后，算法将实际损失下降量与二次模型预测下降量相比：

<!--en:01c8610b-->
- 当边界步满足 $r_k > 0.75$ 时，$\Delta_k$ 翻倍（$0.5 \to 1 \to 2$）；一旦牛顿步装入球内（$k \ge 3$），$\tau = 0$，方法转为纯牛顿法，$6$ 步抵达 $(0, \pi)$。

<!--en:be2f2547-->
::: {.slide title="轨迹对比：牛顿法与信赖域"}

<!--en:7e615035-5-->
[信赖域]{.kicker}

<!--en:ce0b7a3d-->
- **图 (a)：局部马鞍面**：在 $(0.5, 0.3)$ 处，二次模型 $m_0(\mathbf{p})$ 是双曲马鞍面。纯牛顿法跳向原点的驻点，而在球 $\|\mathbf{p}\| \le 0.5$ 内最小化 $m_0$ 则沿向下弯曲的 $y$ 轴前进。

<!--en:fc66f655-->
- **图 (b)：全局轨迹**：信赖域两步逃出不定区，随后扩大 $\Delta$，从第四步起走纯牛顿步（$\tau = 0$），二次收敛至全局最小值 $(0, \pi)$。

<!--en:a4e42d60-->
::: {.slide title="概念检验：曲率、代价与阻尼"}

<!--en:26a317d8-->
[检验理解]{.kicker}

<!--en:ab3740d8-->
检验你对二阶与拟牛顿方法的理解：

<!--en:e7825b8e-->
1. 假设牛顿法已进入二次收敛盆地，且缩放误差为 $\frac{L_2}{2\mu}\|\mathbf{e}_k\| = 10^{-1}$。达到 $10^{-8}$ 需要多少步牛顿法？相比之下，$\kappa = 10^3$ 时的梯度下降需要多少步？

<!--en:2a2faf18-->
2. 在信赖域子问题中，取 $\mathbf{B} = \mathrm{diag}(1, 4)$、$\mathbf{g} = (1, 4)$、半径 $\Delta = 2$，最优乘子 $\tau$ 和步长 $\mathbf{p}$ 是什么？

<!--en:1358f6eb-->
3. 为什么 BFGS 要求曲率条件 $\mathbf{y}_k^\top \mathbf{s}_k > 0$？

<!--en:a1c61764-->
**解答**：**(1) 3 步牛顿法**：缩放误差每步平方（$10^{-1}$ $\to$ $10^{-2}$ $\to$ $10^{-4}$ $\to$ $10^{-8}$）。$\kappa = 10^3$ 的梯度下降每增加一位精度需 $\approx 1{,}150$ 步，七位精度大约需要 **$8{,}050$ 步**。**(2) $\tau = 0$ 且 $\mathbf{p} = (-1, -1)$**：此处 $\mathbf{B} \succ \mathbf{0}$，无约束牛顿步 $-\mathbf{B}^{-1}\mathbf{g} = (-1, -1)$ 的范数为 $\sqrt{2} \approx 1.414 < \Delta = 2$，严格落在球内。**(3) 为保持 $\mathbf{M}_{k+1} \succ \mathbf{0}$**：在二次型 $\mathbf{z}^\top\mathbf{M}_{k+1}\mathbf{z} = \mathbf{w}^\top\mathbf{M}_k\mathbf{w} + (\mathbf{s}_k^\top\mathbf{z})^2 / (\mathbf{y}_k^\top\mathbf{s}_k)$ 中，保持正定当且仅当 $\mathbf{y}_k^\top\mathbf{s}_k > 0$。

<!--en:9526d5ca-->
::: {.slide title="小结：二阶与曲率方法"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:250c6568-->
| 方法 | 步长 / 子问题 | 收敛速率 | 单步内存与计算 | 深度学习中的角色与局限 |

<!--en:92089457-->
| **纯牛顿法** | $\mathbf{p}_k = -(\nabla^2 f_k)^{-1}\mathbf{g}_k$ | 二次收敛（$\|\mathbf{e}_{k+1}\| \le \frac{L_2}{2\mu}\|\mathbf{e}_k\|^2$），仿射不变 | $O(d^2)$ 内存，$O(d^3)$ 求解 | 大 $d$ 代价过高；会被鞍点吸引 |

<!--en:18679a90-->
| **阻尼牛顿法** | 通过 Armijo 线搜索取 $\mathbf{x}_k + \alpha_k \mathbf{p}_k$ | $\nabla^2 f_k \succ \mathbf{0}$ 时全局下降；局部二次（$\alpha_k = 1$） | $O(d^2)$ 内存，$O(d^3)$ 求解 | 防止远离 $\mathbf{x}^\star$ 时过冲，仍需 $\nabla^2 f_k \succ \mathbf{0}$ |

<!--en:052258c2-->
| **BFGS / L-BFGS** | 求解 $\mathbf{M}_{k+1}\mathbf{y}_k = \mathbf{s}_k$ 的秩 2 更新 | 超线性（$d$ 维二次函数 $d$ 步完成） | BFGS：$O(d^2)$；L-BFGS：$O(md)$ | 确定性中等规模拟合的标准方法；对小批量噪声敏感 |

<!--en:f6373c9a-->
| **信赖域** | $\min_{\|\mathbf{p}\| \le \Delta_k} m_k(\mathbf{p})$ $\iff$ $(\mathbf{B}_k + \tau\mathbf{I})\mathbf{p} = -\mathbf{g}_k$ | 逃离负曲率鞍点；局部二次 | 每步求解子问题 | 启发了二阶预条件子中的谱阻尼（$\mathbf{B} + \tau\mathbf{I}$） |
