<!--en:9042de8d-->
# 多元微积分

<!--en:d665c952-->
在上一节中，我们在固定所有其他权重的前提下，研究了损失作为单个权重函数的性质。实际训练绝非如此。梯度下降的每一步都会同时微调所有权重，因此我们需要知道损失如何响应联合移动，以及哪种联合移动能使其下降得最快。仅仅拥有一百万个各自的斜率（每个权重一个），本身并不足以回答这两个问题。

<!--en:9609d42b-->
然而在一个温和的假设下，这些斜率足以同时回答两者。当损失可微时，由斜率组成的向量——称为*梯度*（gradient）——能够在一阶精度下同时预测每一次微小联合移动的效果，并指向上升最快的方向。为了更进一步，区分局部极小值点与鞍点，我们还需要一张由二阶导数构成的对称表——*Hessian 矩阵*（Hessian），它度量了曲面的弯曲方式。本节将展开探讨这两个对象能告诉我们关于多元函数的哪些信息。至于程序如何为一个大型网络实际计算梯度，则是另一个问题，我们将在接下来的 :numref:`sec_mdl-chain-rule-graphs` 中讨论。

<!--en:e339dc63-->
:numref:`sec_calculus` 已经给出了求导法则并展示了梯度的应用。这里我们为其补全理论基础，正如 :numref:`sec_mdl-single_variable_calculus` 为一元情形所做的那样：我们证明线性近似何时成立，以及二阶导数如何对临界点进行分类。整节内容由两个核心结论支撑：多元线性模型与二阶导数检验。关于切平面的简短小节以及结尾的 Lagrange 乘子部分在初读时可以放心跳过。贯穿全节，我们将用一个持续例子检验每个概念：在点 $(0, \log 2)$ 处求值的二元对数求和指数函数（log-sum-exp）$f(x, y) = \log(e^x + e^y)$。它的梯度恰好就是我们熟悉的 softmax。

<!--en:b50c0c6c-->
## 偏导数与梯度

<!--en:7133f178-->
### 偏导数

<!--en:5dc90f87-->
如果我们冻结除 $w_1$ 以外的所有权重，损失就变成了一元函数。它的普通导数就是 :numref:`sec_calculus` 中的*偏导数*（partial derivative）$\partial\ell/\partial w_1$：从几何上看，它是仅改变 $w_1$ 所得到的 $\ell$ 图像的一维切片的斜率。正如在一元微积分中一样，这个斜率预测了单独改变 $w_1$ 一个微小量 $\epsilon_1$ 时的效果：

<!--en:75602cac-->
让我们计算贯穿全节的例子 $f(x, y) = \log(e^x + e^y)$ 的偏导数。固定 $y$ 并对 $x$ 求导得到 $\partial f/\partial x = e^x/(e^x+e^y)$，由对称性可得 $\partial f/\partial y = e^y/(e^x+e^y)$。在点 $(0, \log 2)$ 处，有 $e^x = 1$ 与 $e^y = 2$，因此 $f(0, \log 2) = \log 3 \approx 1.0986$，$\partial f/\partial x = \tfrac13$，以及 $\partial f/\partial y = \tfrac23$。换句话说，单独微调 $y$ 使 $f$ 上升的速度是单独微调 $x$ 的两倍。

<!--en:7a74358f-->
### 可微性与梯度

<!--en:21c17cf5-->
偏导数告诉我们沿每条坐标轴逐一移动时的斜率。它们并不自动告诉我们当所有坐标同时移动时会发生什么，例如当我们从 $(0, \log 2)$ 迈出一步 $\boldsymbol{\epsilon} = (0.01, -0.03)$ 时。人们很容易猜测两个按坐标的变化量只需简单相加，得到 $\tfrac13 \cdot 0.01 + \tfrac23 \cdot (-0.03)$。这种猜测实际上是对 $f$ 在该点附近性态的一个很强的断言，它需要额外的假设。

<!--en:5cf303bd-->
这个假设是：在 $\mathbf{w}$ 附近，函数 $\ell$ 看起来像一个线性函数，其误差比步长衰减得更快。形式上，我们称 $\ell$ 在 $\mathbf{w}$ 处*可微*（differentiable），如果存在线性映射 $\Lambda$ 使得

<!--en:866dcc0f-->
其中 $o(\|\boldsymbol{\epsilon}\|)$ 表示任意除以 $\|\boldsymbol{\epsilon}\|$ 后在 $\boldsymbol{\epsilon} \to \mathbf{0}$ 时趋于零的余项。

<!--en:5f3438e4-->
只要存在这样的线性映射 $\Lambda$，偏导数就能完全确定它。在 :eqref:`eq_mdl-differentiable` 中令 $\boldsymbol{\epsilon} = h\mathbf{e}_i$，两边除以 $h$ 并令 $h \to 0$，必然有 $\Lambda(\mathbf{e}_i) = \partial\ell/\partial w_i$。由于 $\Lambda$ 是线性的，它对任意联合步长 $\boldsymbol{\epsilon}$ 的作用随之固定下来：

<!--en:9f29497a-->
我们将这个由偏导数组成的列向量 $\nabla_{\mathbf{w}}\ell$ 称为 $\ell$ 的*梯度*（gradient）。将其代回 :eqref:`eq_mdl-differentiable`，便得到多元线性近似：

<!--en:036a5e0b-->
不妨将它与一元近似 $f(x+\epsilon) \approx f(x) + \epsilon f'(x)$ 对比：形式完全一致，只是标量斜率换成了向量，普通乘法换成了点积。梯度是唯一的这样一个向量：它与步长的点积给出 $\ell$ 的一阶变化量。在理解梯度的所有方式中，这是最值得铭记的一种。本书通篇将梯度视为列向量。

<!--en:9064f264-->
回到点 $(0, \log 2)$ 处的例子，我们有 $\nabla f = [\tfrac13, \tfrac23]^\top$。将 $\boldsymbol{\epsilon} = (0.01, -0.03)$ 代入 :eqref:`eq_mdl-nabla_use` 预测 $f(0.01, \log 2 - 0.03) \approx \log 3 + \tfrac13 \cdot 0.01 - \tfrac23 \cdot 0.03 \approx 1.081946$。注意，在*每一个*点 $(x, y)$ 处，$\nabla f$ 的两个分量均为正且之和为一：对数求和指数函数的梯度就是 softmax，即 $\mathbf{p} = \operatorname{softmax}(x, y)$，其分量为 $e^x/(e^x+e^y)$ 与 $e^y/(e^x+e^y)$。

<!--en:95cb5786-->
值得停下来看看为什么可微性的要求高于偏导数的单纯存在。考虑 $f(x, y) = 2xy/(x^2+y^2)$ 并令 $f(0, 0) = 0$。沿两条坐标轴 $f$ 恒为零，因此原点处的两个偏导数均为 $0$，这使得常数函数 $0$ 成为唯一可能的线性模型。然而沿对角线 $x = y \neq 0$，无论离原点多近，都有 $f(x, x) = 1$，因此原点处不可能成立任何线性近似。这里 $f$ 在原点甚至不连续，而练习 :exref:`ex_mdl-multivariable-calculus-no-gradient` 表明，即便连续函数在某点所有偏导数都存在，它仍可能在该点不可微。

<!--en:4bb642c6-->
幸运的是，我们很少需要直接检验 :eqref:`eq_mdl-differentiable`。一个方便的充分条件是：所有偏导数在 $\mathbf{w}$ 的某个邻域内存在且在 $\mathbf{w}$ 处连续 :cite:`Rudin.1976`。由于对数求和指数函数的偏导数处处连续，它也处处可微。

<!--en:00caad63-->
可微性的定义只承诺近似误差是 $o(\|\boldsymbol{\epsilon}\|)$，即它比 $\|\boldsymbol{\epsilon}\|$ 衰减得更快。在实践中它究竟快多少？在运行下一个代码单元之前，先猜一猜：当我们将步长 $\boldsymbol{\epsilon} = (0.01, -0.03)$ 缩小十倍时，线性模型的误差会缩小多少倍？下面的实验使用纯 NumPy 来检验。

<!--en:e161ad41-->
当 $\|\boldsymbol{\epsilon}\| \approx 0.03$ 时，线性模型与真实值的差距仅为 $1.79 \times 10^{-4}$（仅在小数点后第四位出现偏差），而且步长每缩小十倍，差距就缩小一百倍。这意味着误差关于步长是二阶的，远比单纯的可微性所保证的更紧。很快，Hessian 矩阵就能让我们精确预测这一差距（:numref:`subsec_mdl-second-order-taylor`）。

<!--en:f2122ebd-->
### 方向导数

<!--en:fab1b612-->
到目前为止，我们一直用梯度来预测微小步长的变化。它同样能给出沿任意方向（而不只是沿坐标轴）的精确瞬时斜率。取任意单位向量 $\mathbf{u}$，将 $\boldsymbol{\epsilon} = h\mathbf{u}$ 代入 :eqref:`eq_mdl-nabla_use`，两边除以 $h$ 并令 $h \to 0$。余项 $o(\|h\mathbf{u}\|)$ 消失，留下

<!--en:66f78010-->
左边的极限称为 $\ell$ 沿 $\mathbf{u}$ 的*方向导数*（directional derivative）；右边表明它恰好就是梯度在 $\mathbf{u}$ 上的投影。因此，单个向量同时编码了所有可能方向上的斜率。

<!--en:5d5cd1b1-->
在点 $(0, \log 2)$ 处，贯穿全节例子的三个方向展示了完整的行为谱系。沿对角线 $\mathbf{u} = (1, 1)/\sqrt{2}$，斜率为 $(\tfrac13 + \tfrac23)/\sqrt{2} = 1/\sqrt{2} \approx 0.707$。事实上，这一斜率在*每一个*点都相同，因为 $f(x+t, y+t) = \log\bigl(e^t(e^x+e^y)\bigr) = f(x, y) + t$：沿对角线移动距离 $\sqrt{2}\,t$ 总会使 $f$ 增加 $t$。沿梯度正反方向 $\mathbf{u} = -(1, 2)/\sqrt{5}$，斜率为 $-(\tfrac13 + \tfrac43)/\sqrt{5} = -\sqrt{5}/3 \approx -0.745$。最后，沿 $\mathbf{u} = (2, -1)/\sqrt{5}$，斜率为 $(\tfrac23 - \tfrac23)/\sqrt{5} = 0$，因此在一阶近似下 $f$ 在该方向上完全不变。

<!--en:a4ad7a20-->
## 梯度的几何意义

<!--en:500b6622-->
### 最速下降

<!--en:d27dcf6d-->
梯度下降（:numref:`sec_linear_regression`）沿损失下降最快的方向将参数微调一小段距离。由 :eqref:`eq_mdl-directional-derivative`，我们要寻找使投影 $\mathbf{v}\cdot\nabla\ell$ 尽可能负的单位向量 $\mathbf{v}$。:numref:`sec_calculus` 通过 $\mathbf{v}$ 与梯度之间夹角的余弦指明了这一方向；而 Cauchy–Schwarz 不等式给出了更简洁的证明，并确认该方向是唯一的。

<!--en:e8815def-->
**命题（最速上升与最速下降）**。*在任意满足 $\nabla \ell \neq \mathbf{0}$ 的点处，在所有单位向量 $\mathbf{v}$ 中，方向导数 $\mathbf{v}\cdot\nabla \ell$ 在 $\mathbf{v} = \nabla\ell/\|\nabla\ell\|$ 处取最大值，在 $\mathbf{v} = -\nabla\ell/\|\nabla\ell\|$ 处取最小值。因此 $+\nabla \ell$ 是最速上升方向，$-\nabla \ell$ 是最速下降方向。*

<!--en:d5b6b0f0-->
**证明**。Cauchy–Schwarz 不等式（:numref:`sec_mdl-geometry-linear-algebraic-ops`）指出 $|\mathbf{v}\cdot\mathbf{g}| \le \|\mathbf{v}\|\|\mathbf{g}\|$，且等号成立当且仅当 $\mathbf{v}$ 与 $\mathbf{g}$ 共线。对单位向量 $\mathbf{v}$ 与 $\mathbf{g} = \nabla \ell$，该不等式写作

<!--en:e1cca1c3-->
上界与下界分别唯一地由与 $\nabla \ell$ 共线的单位向量取到：上界对应 $\mathbf{v} = \nabla \ell/\|\nabla \ell\|$，下界对应 $\mathbf{v} = -\nabla \ell/\|\nabla \ell\|$。$\blacksquare$

<!--en:46f8d59e-->
在我们位于 $(0, \log 2)$ 的例子中，最速下降方向为 $-(1, 2)/\sqrt{5}$，其斜率为 $-\|\nabla f\| = -\sqrt{5}/3 \approx -0.745$，正是刚才计算的三个斜率中最负的一个。沿 $-\nabla_{\mathbf{w}} \ell$ 迈出一步，便得到熟悉的梯度下降更新：

<!--en:20cbf4ef-->
注意，该更新并没有对梯度做归一化。它的步长为 $\eta\|\nabla\ell\|$，当接近极小值点、梯度变小时，步长会自然缩小。

<!--en:5472a183-->
人们很容易忽略，命题中的“单位”指的是单位*欧氏*长度，而这是一种建模选择，并非自然法则。如果我们改为约束步长的每个坐标幅值不超过一，那么最速下降步就变成逐坐标施加的 $-\operatorname{sign}(\nabla \ell)$。在 $(0, \log 2)$ 处，该步长为 $(-1, -1)$，斜率为 $-(\tfrac13 + \tfrac23) = -1$。像 Adam 这样的自适应优化器会将更新的每个坐标除以其尺度的滑动估计（:numref:`chap_optimization`），其行为更接近这种符号步，而非欧氏最速下降。练习 :exref:`ex_mdl-gradient-based-optimization-steepest-other-norms` 探讨了其他范数下的最速下降。

<!--en:73afaf3f-->
### 梯度与等值面

<!--en:7da5b9ec-->
我们还可以直接从等值线图读出梯度，而完全不必谈论步长。$\ell$ 的*等值面*（level set）是所有使 $\ell$ 取固定值 $c$ 的点的集合。由于沿等值面移动会保持 $\ell$ 不变，沿任意切向的方向导数都应为零。

<!--en:dde884f0-->
**命题（梯度垂直于等值面）**。*设 $\ell$ 在 $\mathbf{x}$ 处可微。则 $\nabla \ell(\mathbf{x})$ 与通过 $\mathbf{x}$ 的等值面 $\{\mathbf{x}' : \ell(\mathbf{x}') = c\}$ 在 $\mathbf{x}$ 处的每一个切向正交。*

<!--en:2e27f53d-->
**证明**。若向量 $\mathbf{v}$ 满足 $\mathbf{v} = \boldsymbol{\gamma}'(0)$，其中 $\boldsymbol{\gamma}(t)$ 是位于等值面内的某条可微曲线且 $\boldsymbol{\gamma}(0) = \mathbf{x}$，则称它在 $\mathbf{x}$ 处与等值面*相切*。沿这样一条曲线，对所有 $t$ 均有 $\ell(\boldsymbol{\gamma}(t)) = c$，因此 $t \mapsto \ell(\boldsymbol{\gamma}(t))$ 在 $t = 0$ 处的导数必为零。在一阶近似下，$\boldsymbol{\gamma}(t) = \mathbf{x} + t\mathbf{v} + o(t)$，于是 :eqref:`eq_mdl-nabla_use` 告诉我们该导数等于 $\mathbf{v}\cdot\nabla \ell(\mathbf{x})$。由此可得 $\mathbf{v}\cdot\nabla \ell(\mathbf{x}) = 0$。$\blacksquare$

<!--en:5183af45-->
让我们在贯穿全节的例子上检验这一点。通过 $(0, \log 2)$ 的 $f$ 的等值面是曲线 $e^x + e^y = 3$。沿该曲线求微分得 $e^x\,dx + e^y\,dy = 0$，因此在 $(0, \log 2)$ 处的切向为 $(e^y, -e^x) = (2, -1)$。与梯度做点积可确认 $(2, -1)\cdot(\tfrac13, \tfrac23) = 0$，这正是我们先前找到的零斜率方向。

<!--en:af3ecb54-->
因此，在等值线图上，梯度总是以直角穿过每一条等值线并指向函数值更高的方向。此外，若相邻等值线相差 $\Delta c$ 且间距为 $d$，则横跨它们的斜率约为 $\Delta c/d$，因此在等值线最密集的地方梯度最长（:numref:`fig_mdl-cal-gradient-field`）。

<!--en:6bb54c29-->
![损失 $\ell$ 的等值线（灰色）以及若干点处的梯度 $\nabla \ell$。每个梯度都垂直于所在等值线，指向数值增大的方向，并在等值线最密集处最长。](../img/mdl-cal-gradient-field.svg)

<!--en:52d86457-->
### 切平面

<!--en:e52694e6-->
如果从线性近似 :eqref:`eq_mdl-nabla_use` 中略去误差项，并将预测高度记作 $z$，我们就得到 $f$ 的图像在 $\mathbf{x}_0$ 处的*切平面*（tangent plane）：

<!--en:08cb7848-->
对于点 $(0, \log 2)$ 处的例子，该平面为 $z = \log 3 + \tfrac13 x + \tfrac23 (y - \log 2)$。将 :eqref:`eq_mdl-tangent_plane` 改写为 $\nabla f(\mathbf{x}_0)\cdot(\mathbf{x}-\mathbf{x}_0) - (z - f(\mathbf{x}_0)) = 0$ 可以立刻看出，向量 $[\nabla f(\mathbf{x}_0), -1]^\top$ 垂直于 $(\mathbf{x}, z)$ 空间中的切平面。去掉其高度坐标后留下的 $\nabla f(\mathbf{x}_0)$，正是底平面上等值线的法向量（:numref:`fig_mdl-tangent-plane`）。

<!--en:ae25551e-->
![曲面 $z = f(\mathbf{x})$（蓝色）及其在某一点处的切平面（橙色）。向量 $[-\nabla f, 1]$（即 $[\nabla f, -1]$ 的负向量）垂直于该平面（黑色箭头）。去掉高度坐标后得到 $\nabla f$ 的倍数，它在底平面上（橙色箭头）垂直于通过该点的等值线（黑色）。](../img/mdl-cal-tangent-plane.svg)

<!--en:bba23847-->
### 临界点

<!--en:786f5445-->
深度学习的损失函数过于复杂，远不可能求闭式最小值，但线性模型依然给出了每个极小值点必须遵守的必要条件，而梯度下降也恰好停在满足该条件的位置。在接下来的讨论中，假设 $f$ 定义在整个 $\mathbb{R}^n$ 上并在 $\mathbf{x}_0$ 处可微。

<!--en:063e4186-->
若 $\nabla f(\mathbf{x}_0) \neq \mathbf{0}$，我们可以令 $\boldsymbol{\epsilon} = -\eta\nabla f(\mathbf{x}_0)$（$\eta > 0$）沿其反方向迈出一步。由 :eqref:`eq_mdl-nabla_use`，由此引起的 $f$ 的变化为 $-\eta\|\nabla f(\mathbf{x}_0)\|^2 + o(\eta)$，对任意充分小的 $\eta$ 严格为负。因此 $\mathbf{x}_0$ 不可能是局部极小值点；用 $+\eta$ 重复同一论证可知它也不可能是局部极大值点。于是，**在任意局部极小值点或局部极大值点处，必有 $\nabla f(\mathbf{x}_0) = \mathbf{0}$**。梯度为零的点称为*临界点*（critical point）。这一一阶条件是必要的，但并不充分；下一个例子将展示，为了确信自己找到了全局极值，我们还需要什么。

<!--en:547e3db0-->
考虑 $\psi(x, y) = x e^{-x^2-y^2}$，这是一个在 $x > 0$ 处有正山丘、在 $x < 0$ 处有对称负凹坑的曲面。它的偏导数为

<!--en:7971326b-->
令第二个偏导数为零迫使 $x = 0$ 或 $y = 0$。由于 $x = 0$ 会使第一个偏导数等于 $e^{-y^2} \neq 0$，因此必有 $y = 0$，再由 $1 - 2x^2 = 0$ 得 $x = \pm 1/\sqrt{2}$。这两个临界点处的函数值为 $\psi(\mp 1/\sqrt{2}, 0) = \mp e^{-1/2}/\sqrt{2} \approx \mp 0.4289$。

<!--en:04843eea-->
然而，要得出 $(-1/\sqrt{2}, 0)$ 是*全局*极小值点的结论，我们首先必须知道全局极小值确实存在。在半径 $R = 2$ 的圆盘外部，指数衰减迫使 $|\psi| \le R e^{-R^2} < 0.04$，而在圆盘内部 $\psi(-1/\sqrt{2}, 0) \approx -0.43$。由于 $\psi$ 连续，它在闭圆盘上必能取到最小值；既然该最小值低于 $-0.04$，它就不可能落在边界上，从而必为 $\psi$ 在整个 $\mathbb{R}^2$ 上的全局极小值点，因而也必是临界点。比较两个候选点即可确认 $(-1/\sqrt{2}, 0)$ 是全局极小值点，同样的论证确认 $(+1/\sqrt{2}, 0)$ 是全局极大值点。如果跳过存在性检验，逻辑就会失效：$x^3$ 只有一个临界点，但在任何地方都没有极小值。

<!--en:1bd324ae-->
同时还要注意一阶信息做不到的事：极小值点与极大值点的梯度都为零，因此仅靠梯度无法将它们区分开来。为此，我们转向二阶导数（:numref:`subsec_mdl-second-derivative-test`）。

<!--en:02e03698-->
## Hessian 矩阵

<!--en:2afa2b9f-->
### Hessian 矩阵的对称性

<!--en:b49b02b8-->
线性模型只捕捉一阶性态。一个临界点究竟是极小值点、极大值点还是两者皆非，取决于曲面如何偏离其切平面弯曲，而弯曲程度由二阶导数度量。一个 $n$ 元函数有 $n^2$ 个二阶偏导数：

<!--en:0c3bccd8-->
我们将它们收集成 *Hessian 矩阵*（Hessian matrix）：

<!--en:82a7531b-->
第 $(i, j)$ 个元素度量了当我们沿坐标 $x_i$ 移动时，第 $j$ 个斜率的变化有多快。Hessian 矩阵也记作 $\nabla^2 f$，当函数与求值点在上下文中明确时，我们简记为 $\mathbf{H}$。

<!--en:134409d4-->
对于对数求和指数函数，令 $(x_1, x_2) = (x, y)$，对 softmax 分量 $p_i = e^{x_i}/(e^{x_1}+e^{x_2})$ 再次求导。应用商法则得到 $\partial p_i/\partial x_j = p_i\delta_{ij} - p_ip_j$，其中 $\delta_{ij}$ 在 $i = j$ 时为 $1$，否则为 $0$。写成矩阵形式即

<!--en:75497027-->
这个 $2 \times 2$ 矩阵沿 $(1, 1)$ 的特征值为 $0$，沿 $(1, -1)$ 的特征值为 $\tfrac49$。零特征值与我们先前看到的完全吻合：沿对角线 $(1, 1)$，$f(x+t, y+t) = f(x, y) + t$ 完全是线性的，没有任何曲率。我们将在二阶导数检验中再次遇到这个半正定的奇异 Hessian 矩阵。

<!--en:92ea69bb-->
Hessian 矩阵的 $n^2$ 个元素并非彼此独立。只要 $f$ 二阶连续可微，求导次序就无关紧要，Hessian 矩阵是对称的——这一经典结论称为 Clairaut–Schwarz 定理 :cite:`Rudin.1976`。这种对称性至关重要：它通过谱定理（:numref:`sec_mdl-eigendecompositions`）保证了实特征值与正交特征向量，从而使二阶导数检验成为可能。

<!--en:103ee04b-->
**命题（Hessian 矩阵的对称性；Clairaut–Schwarz 定理）**。*假设 $f$ 的一阶偏导数以及混合偏导数 $\frac{\partial^2 f}{\partial x_i \partial x_j}$ 与 $\frac{\partial^2 f}{\partial x_j \partial x_i}$ 在 $\mathbf{x}$ 附近存在，且混合偏导数在 $\mathbf{x}$ 处连续。则*

<!--en:ee15da65-->
*当这对所有 $i, j$ 都成立时，Hessian 矩阵是对称的：$\mathbf{H}_f = \mathbf{H}_f^\top$。*

<!--en:e3e96e43-->
**证明**。核心思路是将两个混合偏导数都表示为*同一个*量——对称二阶差分

<!--en:c6a7b59c-->
的极限，而该量在交换 $i$ 与 $j$ 时显然保持不变。我们的任务是将 $\Delta_h$ 表示为在邻近某点求值的混合偏导数。定义一元函数 $\varphi(t) = f(\mathbf{x}+t\mathbf{e}_i+h\mathbf{e}_j) - f(\mathbf{x}+t\mathbf{e}_i)$，使得 $h^2\Delta_h = \varphi(h)-\varphi(0)$。连续两次应用中值定理（:numref:`sec_mdl-mvt`），先对 $\varphi$ 应用，再对 $\varphi'$ 内部的一阶偏导数之差沿 $x_j$ 应用，便得到介于 $0$ 与 $h$ 之间的数 $\tau$ 和 $\sigma$，使得

<!--en:272b6d9c-->
因此 $\Delta_h = \frac{\partial^2 f}{\partial x_j \partial x_i}(\boldsymbol{\xi}_h)$，其中 $\boldsymbol{\xi}_h$ 位于以 $\mathbf{x}$ 和 $\mathbf{x} + h\mathbf{e}_i + h\mathbf{e}_j$ 为对角的正方形内，与 $\mathbf{x}$ 的距离不超过 $\sqrt{2}\,|h|$。交换 $i$ 与 $j$ 的角色不改变 $\Delta_h$，并给出 $\Delta_h = \frac{\partial^2 f}{\partial x_i \partial x_j}(\boldsymbol{\xi}'_h)$，该点位于同一正方形内。令 $h \to 0$，混合偏导数在 $\mathbf{x}$ 处的连续性使两个表达式分别趋于 $\mathbf{x}$ 处的两个混合偏导数。既然它们对每个 $h$ 都相等，其极限也必然相等。$\blacksquare$

<!--en:11f2dc33-->
连续性假设是严格必需的：存在这样的函数，其混合偏导数处处存在但在原点不连续，且两者在原点处不相等。

<!--en:1dff931d-->
### 二阶泰勒近似

<!--en:c69bc4fe-->
正如梯度提供了对 $f$ 的最佳线性近似，Hessian 矩阵提供了最佳*二次*近似。为了看清系数的由来，先从一个精确的二次多项式直接读出它们会很有帮助。取 $f(x_1, x_2) = a + b_1x_1 + b_2x_2 + c_{11}x_1^{2} + c_{12}x_1x_2 + c_{22}x_2^{2}$。在原点处计算其函数值、梯度和 Hessian 矩阵 :eqref:`eq_mdl-hess_def`，得到

<!--en:07fb403d-->
将这些部分拼装回去恰好还原原多项式：$f(\mathbf{x}) = f(\mathbf{0}) + \nabla f(\mathbf{0}) \cdot \mathbf{x} + \tfrac12\mathbf{x}^\top \mathbf{H}_f(\mathbf{0})\, \mathbf{x}$。因子 $\tfrac12$ 仅仅是为了抵消对平方项求导时产生的因子 $2$。

<!--en:16751e39-->
对于一般函数 $f$，这个二次式不再精确，但将 $f$ 限制在一条线段上可以揭示它的精确度。假设 $f$ 在连接 $\mathbf{x}_0$ 与 $\mathbf{x}$ 的线段附近二阶连续可微。记位移为 $\boldsymbol{\delta} = \mathbf{x} - \mathbf{x}_0$，并考虑一元切片 $\varphi(t) = f(\mathbf{x}_0 + t\boldsymbol{\delta})$。由线性模型 :eqref:`eq_mdl-nabla_use`，其一阶导数为 $\varphi'(t) = \sum_i \frac{\partial f}{\partial x_i}(\mathbf{x}_0 + t\boldsymbol{\delta})\,\delta_i$。由于该和式中的每个偏导数本身都可微，再应用一次相同步骤便得到二阶导数：$\varphi''(t) = \sum_{i,j} \delta_j\frac{\partial^2 f}{\partial x_j\partial x_i}(\mathbf{x}_0 + t\boldsymbol{\delta})\,\delta_i = \boldsymbol{\delta}^\top \mathbf{H}_f(\mathbf{x}_0 + t\boldsymbol{\delta})\,\boldsymbol{\delta}$。

<!--en:ef94d952-->
现在对 $\varphi$ 在 $0$ 与 $1$ 之间应用带 Lagrange 余项的一阶一元泰勒定理（:numref:`subsec_mdl-taylor-series`）：存在某个 $\tau \in (0, 1)$ 使得 $\varphi(1) = \varphi(0) + \varphi'(0) + \tfrac12\varphi''(\tau)$。翻译回 $f$ 即得

<!--en:a0630ce3-->
这个恒等式是精确的，代价是 Hessian 矩阵需在未知的中间点 $\boldsymbol{\xi}$ 处求值，而不是在 $\mathbf{x}_0$ 处。由于二阶偏导数连续，用 $\mathbf{H}_f(\mathbf{x}_0)$ 替换 $\mathbf{H}_f(\boldsymbol{\xi})$ 对二次项造成的改动至多为 $\tfrac12\|\mathbf{H}_f(\boldsymbol{\xi}) - \mathbf{H}_f(\mathbf{x}_0)\|\,\|\boldsymbol{\delta}\|^2 = o(\|\boldsymbol{\delta}\|^2)$。由此得到*二阶泰勒近似*（second-order Taylor approximation）：

<!--en:e7499c49-->
这一二次模型与 $f$ 的误差比步长平方衰减得更快，且它是唯一具有该性质的二次函数。只要 $f$ 具有三阶连续导数，误差就是步长的三阶小量。

<!--en:90c65b03-->
沿任意单一方向 $\mathbf{v}$，步长 $t\mathbf{v}$ 产生的二次项为 $\tfrac{t^2}{2}\mathbf{v}^\top\mathbf{H}\mathbf{v}$。数值 $\mathbf{v}^\top\mathbf{H}\mathbf{v} = \tfrac{d^2}{dt^2}f(\mathbf{x}_0 + t\mathbf{v})\big|_{t=0}$ 称为*二阶方向导数*（second directional derivative）：它度量了 $f$ 沿 $\mathbf{v}$ 的切片的曲率。

<!--en:7e6611aa-->
现在我们可以解释第一个代码单元中线性模型留下的差距了。对于从 $(0, \log 2)$ 出发的步长 $\boldsymbol{\epsilon} = (0.01, -0.03)$，Hessian 矩阵 :eqref:`eq_mdl-lse-hessian` 预测的二阶修正为 $\tfrac12\boldsymbol{\epsilon}^\top\mathbf{H}\boldsymbol{\epsilon} = \tfrac19(\epsilon_1 - \epsilon_2)^2 = \tfrac19 (0.04)^2 \approx 1.78 \times 10^{-4}$，与实测差距 $1.786 \times 10^{-4}$ 高度吻合。让我们在代码中同时验证 $\mathbf{H}$ 的特征值与预测差距。

<!--en:8acdc02d-->
矩阵本身及其特征值 $0$ 和 $\tfrac49$ 均与 :eqref:`eq_mdl-lse-hessian` 一致。预测差距 $1.7778 \times 10^{-4}$ 与 $1.7778 \times 10^{-6}$ 和实测值 $1.786 \times 10^{-4}$、$1.779 \times 10^{-6}$ 在前两到三位有效数字上吻合。第一个差距中约 $10^{-6}$ 的微小残留来自三阶项，当步长缩小十倍时，该残留缩小约一千倍，消失在打印出的小数位之下。

<!--en:bb925f99-->
在对数求和指数的例子中，有一个方向完全平坦。我们再看一个在两个方向上都弯曲的函数：位于基准点 $\mathbf{x}_0 = (-1, 0)$ 处的 $\psi(x, y) = xe^{-x^2-y^2}$。由先前计算的偏导数可得 $\psi(-1, 0) = -e^{-1}$ 且 $\nabla \psi(-1, 0) = (-e^{-1}, 0)$，再次求导得到 $\mathbf{H}_\psi(-1, 0) = 2e^{-1}\mathbf{I}$。将这些代入 :eqref:`eq_mdl-second_taylor`，便得到二次模型 $q(x, y) = e^{-1}\bigl(-1 - (x+1) + (x+1)^2 + y^2\bigr)$。如 :numref:`fig_mdl-taylor-quadratic` 所示，曲面与其二次近似在 $(-1, 0)$ 附近几乎难以区分，只有在远离该点后才逐渐分离。

<!--en:6b6b4742-->
![曲面 $z = xe^{-x^2-y^2}$（蓝色）及其在基准点 $(-1, 0)$ 处的二阶泰勒二次曲面（橙色）。两者在该点处函数值、斜率与曲率完全一致，因此在基准点附近几乎难以区分，在远处才彼此分离。](../img/mdl-cal-taylor-quadratic.svg)

<!--en:c8a7b475-->
如果这一二次模型的误差确实是三阶的，那么将步长加倍应使差距增大到大约八倍。下一个代码单元在距 $(-1, 0)$ 每个坐标偏移 $d$ 处求值 $\psi$ 与 $q$，以检验这一点。

<!--en:db07343c-->
不出所料，差距在基准点处为零，而将步长从 $0.05$ 加倍至 $0.1$ 会使差距增大到略低于八倍（从 $0.000119$ 增至 $0.000921$），符合三阶余项的规律。在每一步拟合这一局部二次模型并直接跳到*它的*极小值点，就是牛顿法——:numref:`subsec_mdl-newton` 已在一元情形中介绍过它，而 :numref:`subsec_gd-newton` 将其发展为多元优化器。

<!--en:9c91f467-->
### 二阶导数检验

<!--en:dc9e1acd-->
在临界点 $\mathbf{x}_0$ 处，:eqref:`eq_mdl-second_taylor` 中的线性项消失。因此，在 $\mathbf{x}_0$ 附近，函数在 $o(\|\mathbf{x} - \mathbf{x}_0\|^2)$ 误差内表现得就像它的二次项：只要曲率非零，当我们沿方向 $\mathbf{v}$ 离开时 $f$ 是上升还是下降，完全由 $\mathbf{v}^\top\mathbf{H}\mathbf{v}$ 的符号决定。

<!--en:c8fc0703-->
$\mathbf{H}$ 的特征值将这些符号梳理得一清二楚。由于 $\mathbf{H}$ 对称，谱定理（:numref:`sec_mdl-eigendecompositions`）保证了存在一组实特征值 $\lambda_i$ 及其标准正交特征向量基 $\mathbf{q}_i$。在该基下展开，二次型化为一个简单的加权平方和：

<!--en:17c69ad4-->
由此公式可以一眼看清局部几何形态。若所有 $\lambda_i > 0$，则每个方向上的曲率都严格为正，且至少为 $\lambda_{\min}\|\mathbf{v}\|^2$。若特征值正负兼具，则曲面沿某些特征向量向上弯曲，沿另一些特征向量向下弯曲。

<!--en:d90e5c7f-->
**命题（二阶条件）**。*设 $f$ 在临界点 $\mathbf{x}_0$ 附近二阶连续可微，并记 $\mathbf{H} = \mathbf{H}_f(\mathbf{x}_0)$。*

<!--en:e2a9cbcb-->
1. *若 $\mathbf{x}_0$ 是局部极小值点，则 $\mathbf{H} \succeq 0$（所有特征值均 $\ge 0$）。*

<!--en:cb1fc083-->
2. *若 $\mathbf{H} \succ 0$（所有特征值均 $> 0$），则 $\mathbf{x}_0$ 是严格局部极小值点。*

<!--en:6bd2b7a4-->
3. *若 $\mathbf{H}$ 同时拥有正、负特征值，则无论是否存在零特征值，$\mathbf{x}_0$ 既不是局部极小值点也不是局部极大值点：它是一个鞍点（saddle point）。*

<!--en:c7980fe2-->
*对极大值点的相应结论可通过将命题应用于 $-f$ 得到。当 $\mathbf{H}$ 奇异且半定时，情况 2 与情况 3 均不适用，二阶导数检验无法得出结论。*

<!--en:e74fe08c-->
**证明**。（1）反设对某个方向 $\mathbf{v}$ 有 $\mathbf{v}^\top\mathbf{H}\mathbf{v} < 0$。一元切片 $\varphi(t) = f(\mathbf{x}_0 + t\mathbf{v})$ 满足 $\varphi'(0) = \nabla f(\mathbf{x}_0)\cdot\mathbf{v} = 0$ 与 $\varphi''(0) = \mathbf{v}^\top\mathbf{H}\mathbf{v} < 0$。由一元二阶导数检验，$\varphi$ 在 $t = 0$ 处有严格局部极大值，因此 $f$ 在距 $\mathbf{x}_0$ 任意近处都取到严格小于 $f(\mathbf{x}_0)$ 的值，与 $\mathbf{x}_0$ 为局部极小值点矛盾。

<!--en:268cc3ef-->
（2）这一步需要格外小心，因为我们必须同时在所有方向上一致地控制余项。利用 $\nabla f(\mathbf{x}_0) = \mathbf{0}$ 时的精确泰勒恒等式，在从 $\mathbf{x}_0$ 到 $\mathbf{x}_0 + \boldsymbol{\delta}$ 的线段上存在点 $\boldsymbol{\xi}$ 使得 $f(\mathbf{x}_0 + \boldsymbol{\delta}) - f(\mathbf{x}_0) = \tfrac12 \boldsymbol{\delta}^\top\mathbf{H}_f(\boldsymbol{\xi})\boldsymbol{\delta}$。将 Hessian 矩阵拆分为 $\mathbf{H}_f(\boldsymbol{\xi}) = \mathbf{H} + \bigl(\mathbf{H}_f(\boldsymbol{\xi}) - \mathbf{H}\bigr)$。由 :eqref:`eq_mdl-quadform-eig`，主项满足 $\boldsymbol{\delta}^\top\mathbf{H}\boldsymbol{\delta} \ge \lambda_{\min}\|\boldsymbol{\delta}\|^2$。由二阶偏导数的连续性，对所有充分小的 $\boldsymbol{\delta}$ 有 $\|\mathbf{H}_f(\boldsymbol{\xi}) - \mathbf{H}\| \le \tfrac12\lambda_{\min}$。结合两个界即得，对任意充分小的 $\boldsymbol{\delta} \neq \mathbf{0}$，有 $f(\mathbf{x}_0 + \boldsymbol{\delta}) - f(\mathbf{x}_0) \ge \tfrac12\bigl(\lambda_{\min} - \tfrac12\lambda_{\min}\bigr)\|\boldsymbol{\delta}\|^2 = \tfrac14\lambda_{\min}\|\boldsymbol{\delta}\|^2 > 0$。

<!--en:982c362b-->
（3）沿满足 $\lambda > 0$ 的特征向量，切片 $\varphi$ 满足 $\varphi'(0) = 0$ 且 $\varphi''(0) = \lambda > 0$，因此 $f$ 在距 $\mathbf{x}_0$ 任意近处都取到严格大于 $f(\mathbf{x}_0)$ 的值；沿满足 $\lambda < 0$ 的特征向量，它则取到严格更小的值。$\blacksquare$

<!--en:38887e85-->
在三条结论中，第二条是最值得记住的，也是唯一需要真正花功夫证明的一条。同时还要注意，无法定论的情形并非仅仅是理论脚注：沿零特征向量方向二次模型完全平坦，主导权交给了高阶项。例如，$x^2 + y^4$ 与 $x^2 - y^4$ 在原点共享同一个 Hessian 矩阵 $\operatorname{diag}(2, 0)$，但前者在原点有严格极小值，后者却是鞍点（练习 :exref:`ex_mdl-multivariable-calculus-flat` 进一步推进了这一现象）。:numref:`fig_mdl-cal-second-derivative-test` 在贯穿全节例子的二次模型上展示了全部四种情况。

<!--en:c2d40d5c-->
![二次模型 $\tfrac12\mathbf{v}^\top\mathbf{H}\mathbf{v}$ 的等值线（灰色）、特征向量方向及其特征值（虚线）以及下降箭头 $-\mathbf{H}\mathbf{v}$（红色）。(a) $\mathbf{H}\succ 0$：极小值点，所有下降箭头均指向内部。(b) $\mathbf{H}\prec 0$：极大值点。(c) 不定：鞍点；下降流沿一个特征向量流向中心，沿另一个特征向量流出。(d) 奇异且半定：二次模型沿零特征向量完全平坦，二阶检验无法定论。](../img/mdl-cal-second-derivative-test.svg)

<!--en:70d2d1a3-->
在 :numref:`fig_mdl-cal-second-derivative-test` 中，子图 (a) 展示了 $\psi$ 在 $(-1/\sqrt{2}, 0)$ 处的 Hessian 矩阵，其等于 $e^{-1/2}\operatorname{diag}(2\sqrt{2}, \sqrt{2})$；子图 (b) 展示了它在 $(+1/\sqrt{2}, 0)$ 处的负矩阵。子图 (c) 展示了 $x^4 + y^4 - 4xy$ 的原点，其 Hessian 矩阵为 $\left(\begin{smallmatrix} 0 & -4 \\ -4 & 0 \end{smallmatrix}\right)$。子图 (d) 纯粹借用了对数求和指数的 Hessian 矩阵 :eqref:`eq_mdl-lse-hessian` 作为示例矩阵：对数求和指数本身没有临界点，因为它的梯度——softmax——永远不会为零。

<!--en:668d5c21-->
当我们用数值方法实现二阶导数检验并在平坦方向上运行时会发生什么？由有限差分构造的 Hessian 矩阵几乎从不会给出精确的零特征值，因此我们必须选定一个容差，将低于该容差的特征值视为零。在下一个代码单元中，中心混合差分 `fxy` 正是以 $(x-h, y-h)$ 为锚点、步长为 $2h$ 的二阶差分 :eqref:`eq_mdl-second-difference`。

<!--en:b10167e7-->
在 $(-1/\sqrt{2}, 0)$ 处，特征值为 $0.858$ 和 $1.716$（与 $\sqrt{2}e^{-1/2}$ 和 $2\sqrt{2}e^{-1/2}$ 吻合），确认了我们先前找到的全局极小值点。在 $(+1/\sqrt{2}, 0)$ 处，两者同时变号，确认了极大值点。在 $x^4 + y^4 - 4xy$ 的原点处，特征值为 $\pm 4$，给出一个上升与下降方向 $(1, -1)$ 和 $(1, 1)$ 偏离坐标轴旋转的鞍点。第四个点最具启发性。在 $x^2 + y^4$ 的原点处，有限差分沿平坦方向返回 $2h^2 = 2 \times 10^{-8}$；由于该值低于容差，程序正确地报告了“无法定论”（inconclusive），尽管原点实际上是严格极小值点。二阶信息根本看不到四次项的上升，正是容差阻止了数值检验做出错误断言。

<!--en:f99c801e-->
### 高维空间中的鞍点

<!--en:fd6c0cb3-->
在 $n$ 维空间中，局部极小值点要求 Hessian 矩阵的所有 $n$ 个特征值非负，非退化极小值点则要求所有 $n$ 个特征值严格为正。如果随机临界点处各特征值的符号像独立抛硬币一样分布，那么全部 $n$ 个特征值都落为正的概率为 $2^{-n}$，在 $n$ 很大时就已经微乎其微。

<!--en:f6774257-->
令人惊讶的是，这种抛硬币启发式实际上还*高估*了找到极小值点的概率。考虑来自高斯正交系综（Gaussian orthogonal ensemble）的随机对称矩阵，其对角元素的方差是非对角元素的两倍。即便在 $n = 2$ 时，两个特征值同时为正的精确概率也只有 $(1 - 1/\sqrt{2})/2 \approx 0.146$，而非 $0.25$（练习 :exref:`ex_mdl-multivariable-calculus-random-hessians`）。当 $n$ 很大时，这一概率的衰减速度远超指数级，形如 $\exp\bigl(-\tfrac{\ln 3}{4}n^2\bigr)$ :cite:`Dean.Majumdar.2006`，因为随机对称矩阵的特征值彼此排斥，几乎不会全部挤到零的同一侧。

<!--en:f3f27090-->
因此，在随机高维地形中，典型（高）函数值处的临界点绝大多数都是鞍点。只有在低函数值处，Hessian 矩阵才会向正特征值偏移，使极小值点开始占主导地位 :cite:`Bray.Dean.2007`。神经网络也表现出同样的行为：当用牛顿法在小型网络的损失曲面上搜寻临界点时，高损失临界点都是鞍点 :cite:`Dauphin.Pascanu.Gulcehre.ea.2014`。在实践中，当优化器停滞在高损失处时，陷入糟糕的局部极小值点是最不可能的解释。优化器更可能是在鞍点附近徘徊，或者更常见地，正在穿越一个梯度其实并不小、但病态严重的区域。

<!--en:74573f56-->
## 约束优化与 Lagrange 乘子

<!--en:92f59f8e-->
到目前为止，我们的变量可以朝任意方向自由移动。然而许多机器学习问题将参数限制在某个曲面上：归一化为单位长度的权重、约束为和为一的概率，或是曲线上距离原点最近的点。在所有这些问题中，我们都希望在约束 $g(\mathbf{x}) = c$ 下最小化 $f(\mathbf{x})$。无约束条件 $\nabla f = \mathbf{0}$ 不再成立，因为在最优可行点处 $\nabla f$ 未必为零；它只需沿停留在约束曲面上的移动不产生一阶下降即可。令人惊叹的是，取代 $\nabla f = \mathbf{0}$ 的条件直接来自等值面的几何性质，完全不需要用到任何二阶导数。

<!--en:20b5305b-->
设 $f$ 与 $g$ 可微。在可行点处，容许的无穷小移动是与约束曲面 $\{g = c\}$ 相切的方向 $\mathbf{v}$。在约束局部极小值点 $\mathbf{x}^\star$ 处，任何容许移动都不能使 $f$ 产生一阶下降，因此对每个切向 $\mathbf{v}$ 均有 $\mathbf{v}\cdot\nabla f(\mathbf{x}^\star) \ge 0$。由于 $-\mathbf{v}$ 同样是切向，等号必然成立：$\nabla f(\mathbf{x}^\star)$ 与所有切向正交。根据前面的等值面命题，$\nabla g(\mathbf{x}^\star)$ 也与所有切向正交，这迫使两个梯度共线。

<!--en:af1fec9d-->
**命题（Lagrange 条件）**。*设 $\mathbf{x}^\star$ 是 $f$ 在 $\{\mathbf{x} : g(\mathbf{x}) = c\}$ 上的局部极小值点。假设 $f$ 在 $\mathbf{x}^\star$ 处可微，$g$ 在 $\mathbf{x}^\star$ 附近连续可微，且 $\nabla g(\mathbf{x}^\star) \neq \mathbf{0}$。则存在标量 $\mu$——称为 Lagrange 乘子（Lagrange multiplier）——使得*

<!--en:f5ce028e-->
**证明**。证明依赖于关于约束集的一个几何事实。在后两条假设下，$\{g = c\}$ 在 $\mathbf{x}^\star$ 附近是光滑曲面，且每个满足 $\nabla g(\mathbf{x}^\star)\cdot\mathbf{v} = 0$ 的向量 $\mathbf{v}$ 都是位于 $\{g = c\}$ 内、满足 $\boldsymbol{\gamma}(0) = \mathbf{x}^\star$ 的某条可微曲线 $\boldsymbol{\gamma}$ 的速度 $\boldsymbol{\gamma}'(0)$ :cite:`Rudin.1976`。沿这样一条曲线，一元函数 $t \mapsto f(\boldsymbol{\gamma}(t))$ 在 $t = 0$ 处有局部极小值，因此其在该点的导数必为零。正如等值面证明中一样，该导数等于 $\mathbf{v}\cdot\nabla f(\mathbf{x}^\star)$。于是，$\nabla f(\mathbf{x}^\star)$ 与所有正交于 $\nabla g(\mathbf{x}^\star)$ 的向量 $\mathbf{v}$ 构成的整个超平面正交。唯一与该超平面正交的向量是 $\nabla g(\mathbf{x}^\star)$ 的标量倍，因此 $\nabla f(\mathbf{x}^\star) = \mu\nabla g(\mathbf{x}^\star)$。$\blacksquare$

<!--en:2568b0a5-->
从几何上看，在约束最优点处，$f$ 与 $g$ 的梯度平行，意味着通过 $\mathbf{x}^\star$ 的 $f$ 的等值面与约束曲面相切。从代数上看，将 :eqref:`eq_mdl-lagrange-condition` 的 $n$ 个方程与约束 $g(\mathbf{x}) = c$ 联立，就得到关于 $n + 1$ 个未知数 $\mathbf{x}$ 与 $\mu$ 的 $n + 1$ 个方程。

<!--en:6f721060-->
举一个具体例子，让我们求双曲线 $xy = 1$ 上离原点最近的点：即在约束 $g(x, y) = xy = 1$ 下最小化 $f(x, y) = x^2 + y^2$。两个梯度分别为 $\nabla f = (2x, 2y)$ 与 $\nabla g = (y, x)$，且在双曲线上处处有 $\nabla g \neq \mathbf{0}$。Lagrange 条件给出 $2x = \mu y$ 与 $2y = \mu x$。将第二个方程代入第一个方程得 $4x = \mu^2 x$，即 $x(4 - \mu^2) = 0$。由于在 $xy = 1$ 上不可能有 $x = 0$，必有 $\mu = \pm 2$。若取 $\mu = -2$，则 $y = -x$，于是 $xy = -x^2 = 1$，无实数解。因此只能取 $\mu = 2$ 与 $x = y$，得到两个候选点 $(1, 1)$ 与 $(-1, -1)$，对应的函数值均为 $f = 2$。因为在双曲线的每一支上，当 $x \to 0$ 或 $|x| \to \infty$ 时 $f = x^2 + 1/x^2$ 无界增长，全局极小值必然存在，所以这两个点确实就是最近点。在 $(1, 1)$ 处，圆 $x^2 + y^2 = 2$ 与双曲线相切，且 $\nabla f = (2, 2) = 2\,\nabla g$（:numref:`fig_mdl-lagrange-tangency`）。

<!--en:4fce73a6-->
![双曲线 $xy = 1$ 上距原点最近的点。在 $(1, 1)$ 处，圆 $x^2+y^2=2$ 与双曲线相切，且 $\nabla f = (2,2) = 2\nabla g$，即 $\mu = 2$；镜像解 $(-1,-1)$ 位于图幅之外。在非最优的可行点处，两个梯度指向不同方向，$\nabla f$ 沿约束方向保留了非零分量。](../img/mdl-cal-lagrange-tangency.svg)

<!--en:a8a6a271-->
双曲线让几何图像易于绘制，但同一工具也能把我们直接带回贯穿全节的例子。考虑在约束 $\sum_i p_i = 1$ 下，在概率向量 $\mathbf{p}$ 上最大化 $\mathbf{z}\cdot\mathbf{p} - \sum_i p_i\log p_i$。写出 Lagrange 条件得对每个坐标 $i$ 有 $z_i - \log p_i - 1 = \mu$，这意味着 $p_i \propto e^{z_i}$。因此最优分布正是 softmax，而达到的最大值就是对数求和指数函数（:numref:`sec_mdl-lagrangian-duality`）。

<!--en:d64b21bc-->
正则性假设 $\nabla g(\mathbf{x}^\star) \neq \mathbf{0}$ 不能省去：缺少它时，Lagrange 乘子可能根本不存在（练习 :exref:`ex_mdl-multivariable-calculus-rayleigh` 给出了一个简洁的反例）。稍后，:numref:`sec_mdl-constrained-optimization-duality` 将通过 KKT 条件把这一结论推广到不等式约束，而 :numref:`sec_mdl-lagrangian-duality` 将展开对偶问题。

<!--en:f272a6fc-->
本节的每个结论都假定梯度已经已知。对于黑板上的二元公式，手算梯度毫不费力；而对于拥有百万权重的神经网络，如何高效地求得梯度才是真正的难点。

<!--en:30ac03ff-->
## 小结

<!--en:c5a25a9a-->
可微函数在一阶近似下的变化量等于步长与梯度的点积；仅有偏导数存在并不能保证这一点。从几何上看，负梯度指向最速下降方向，而梯度垂直于每一条等值面。再高一阶，对称 Hessian 矩阵定义了局部二次近似：在临界点处，其特征值的符号区分极小值点、极大值点与鞍点，而奇异半定 Hessian 矩阵则使检验无法定论。当变量受限于约束曲面 $g(\mathbf{x}) = c$ 时，等值面的几何性质以 Lagrange 条件 $\nabla f = \mu\nabla g$ 取代了 $\nabla f = \mathbf{0}$。

<!--en:2294243a-->
## 练习

<!--en:9541909e-->
1. **有方向导数却无梯度**。设当 $(x, y) \neq (0, 0)$ 时 $f(x, y) = x^2 y / (x^2 + y^2)$，且 $f(0, 0) = 0$。
    1. 证明 $f$ 在原点连续。
    1. 计算 $f$ 在原点处的两个偏导数，以及沿任意单位向量 $\mathbf{u} = [\cos\theta, \sin\theta]^\top$ 的方向导数。
    1. 证明不存在向量 $\mathbf{g}$ 能将这些方向导数表示为 $\mathbf{u}\cdot\mathbf{g}$，从而 $f$ 在原点不可微。:numref:`subsec_mdl-gradient` 中可微性充分条件的哪条假设失效了？这个函数揭示了那里的反例 $2xy/(x^2+y^2)$ 所未能展示的什么事实？
   :exlabel:`ex_mdl-multivariable-calculus-no-gradient`

<!--en:472b9572-->
1. **拉长碗面的梯度**。设 $f(x, y) = x^2 + \kappa y^2$，其中 $\kappa \ge 1$。其极小值点在原点，$\kappa$ 度量了 $f$ 沿 $y$ 方向的弯曲程度比沿 $x$ 方向强多少倍。
    1. 求通过 $(1, 1)$ 的 $f$ 的等值线的一个切向量，验证它与 $\nabla f(1, 1)$ 正交，并计算 $-\nabla f(1, 1)$ 与从 $(1, 1)$ 指向极小值点的方向 $-[1, 1]^\top$ 之间的夹角。在哪些点 $(x, y) \neq (0, 0)$ 处，负梯度恰好指向极小值点？
    1. 求该夹角余弦在所有 $(x, y) \neq (0, 0)$ 上的最小值以及取到最小值的点。（提示：令 $\rho = y/x$ 并对 $\rho$ 最小化。）计算 $\kappa = 10$ 时的取值。随着 $\kappa$ 增大，这一结果对在此类损失上执行梯度下降意味着什么？

<!--en:01af43f9-->
1. **平坦方向**。
    1. 给出三个关于 $(x, y)$ 的函数，它们在原点处均有临界点且 Hessian 矩阵均为 $\operatorname{diag}(2, 0)$：一个具有严格局部极小值，一个具有非严格局部极小值，另一个不具有局部极小值。
    1. 函数 $f(x, y) = (x - y^2)(x - 2y^2)$ 在原点处的 Hessian 矩阵同样为 $\operatorname{diag}(2, 0)$。证明它限制在通过原点的每一条直线上时都在原点取得严格局部极小值。画出平面上 $f < 0$ 的区域，并证明原点仍不是 $f$ 的局部极小值点。这对通过沿少数几个方向探测损失来检验临界点的做法意味着什么？
    1. *猴鞍面*（monkey saddle）$f(x, y) = x^3 - 3xy^2$ 在原点处有临界点。计算它在该点的 Hessian 矩阵，将 $f$ 写成极坐标形式，并找出使 $f$ 下降的方向。与鞍面 $x^2 - y^2$ 相比，$\|\nabla f\|$ 如何随到原点的距离标度？这对从两个鞍点附近出发的梯度下降意味着什么？
   :exlabel:`ex_mdl-multivariable-calculus-flat`

<!--en:31a5798a-->
1. [code] **随机 Hessian 矩阵**。● 局部极小值点要求 Hessian 矩阵的所有 $n$ 个特征值非负，非退化极小值点则要求全部为正；本节的抛硬币启发式将后者的概率估计为 $2^{-n}$。在随机对称矩阵 $\mathbf{A} = (\mathbf{G} + \mathbf{G}^\top)/\sqrt{2}$ 上检验这一启发式，其中 $n \times n$ 矩阵 $\mathbf{G}$ 的元素独立同分布于标准正态分布。
    1. 对 $n = 2$，证明 $s = (a_{11} + a_{22})/2$、$d = (a_{11} - a_{22})/2$ 与 $a_{12}$ 是相互独立的标准正态变量，且 $\mathbf{A} \succ 0$ 当且仅当 $s > \sqrt{d^2 + a_{12}^2}$。利用三维标准正态分布的旋转对称性精确计算 $P(\mathbf{A} \succ 0)$，并与 $2^{-2}$ 比较。
    1. 用蒙特卡洛方法估计 $n = 1, \ldots, 6$ 时的 $P(\mathbf{A} \succ 0)$：对 $n \le 5$ 抽样 $10^6$ 次，对 $n = 6$ 分批抽样 $10^7$ 次。在同一张图上绘制 $\log P$ 与 $\log 2^{-n}$ 随 $n$ 的变化，并用关于 $n$ 的二次多项式拟合你的估计值。:citet:`Dean.Majumdar.2006` 证明大 $n$ 时有 $\log P \approx -\tfrac{\ln 3}{4} n^2$。将此系数与你拟合的二次项系数对比。抛硬币启发式是高估还是低估了极小值点的概率？它忽略了特征值的哪条性质？
    1. 当 $n$ 很大时，$\mathbf{A}$ 的最小特征值接近 $-2\sqrt{n}$。对 $n = 5, 10, 20$，找出使一半矩阵 $\mathbf{A} + \beta\mathbf{I}$ 正定的平移量 $\beta$，并与 $2\sqrt{n}$ 比较。在 :citet:`Bray.Dean.2007` 研究的随机地形中，临界点处的 Hessian 矩阵表现得就像这样一个平移矩阵，且平移量随临界点处随机函数值的降低而增大。你的结果对低损失临界点有何启示？
   :exlabel:`ex_mdl-multivariable-calculus-random-hessians`

<!--en:c1f37814-->
1. [extended] **线性网络的鞍点**。●● 设 $\mathbf{A}$ 为对称 $n \times n$ 矩阵，具有特征值 $\lambda_1 > \lambda_2 > \cdots > \lambda_n > 0$ 与标准正交特征向量 $\mathbf{q}_1, \ldots, \mathbf{q}_n$。一个具有单个隐藏单元、输入权重 $\mathbf{v}$ 和输出权重 $\mathbf{u}$ 的线性网络将 $\mathbf{x}$ 映射为 $\mathbf{u}\mathbf{v}^\top\mathbf{x}$。在白化输入（$\mathbb{E}[\mathbf{x}\mathbf{x}^\top] = \mathbf{I}$）与目标 $\mathbf{A}\mathbf{x}$ 上训练时，其期望平方误差的一半为

   $$\ell(\mathbf{u}, \mathbf{v}) = \tfrac12 \|\mathbf{A} - \mathbf{u}\mathbf{v}^\top\|_F^2.$$

   :citet:`Baldi.Hornik.1989` 证明了此类线性网络的所有局部极小值点都是全局极小值点。本题将推导全部临界点，并将其与 :citet:`Dauphin.Pascanu.Gulcehre.ea.2014` 在非线性网络上测得的损失–指标关系对比；临界点的*指标*（index）定义为该点 Hessian 矩阵负特征值的比例。
    1. 计算 $\nabla_{\mathbf{u}} \ell$ 与 $\nabla_{\mathbf{v}} \ell$。证明临界点由原点以及满足 $\alpha \neq 0$ 的点 $\mathbf{u} = \alpha\mathbf{q}_i$、$\mathbf{v} = (\lambda_i / \alpha)\mathbf{q}_i$ 组成，并计算各临界点处的 $\ell$。
    1. 计算平衡点 $\mathbf{u} = \mathbf{v} = \sqrt{\lambda_i}\,\mathbf{q}_i$ 与原点处 $2n \times 2n$ Hessian 矩阵的特征值。（在特征向量基下，Hessian 矩阵分解为若干 $2 \times 2$ 块，每块对应 $\mathbf{u}$ 与 $\mathbf{v}$ 沿 $\mathbf{q}_j$ 的一对坐标。）每个临界点处有多少个负特征值？用 $\ell$ 的一种对称性解释零特征值，并得出每个局部极小值点都是全局极小值点的结论。
    1. 取 $n = 4$、$(\lambda_1, \ldots, \lambda_4) = (4, 3, 2, 1)$ 及随机标准正交特征向量基。从多个不同尺度的随机起点出发运行牛顿法，记录它到达的每个临界点的损失与指标。由于除原点外每个临界点处的 Hessian 矩阵均奇异，请用最小二乘法求解每一步牛顿步。仿照 :citet:`Dauphin.Pascanu.Gulcehre.ea.2014` 的图 1 绘制损失随指标变化的图像。牛顿法停留在各类临界点的频率分别是多少？从小随机初始化出发的梯度下降又会停在哪里？
    1. 用两个隐藏单元的 $\mathbf{U}\mathbf{V}^\top$ 替换 $\mathbf{u}\mathbf{v}^\top$，使 $\mathbf{U}$ 与 $\mathbf{V}$ 为 $4 \times 2$ 矩阵。根据秩一分析预测临界点的损失值，并用牛顿法加以验证。临界点处的 Hessian 矩阵有多少个零特征值？它们对应什么对称性？指标是损失的单调函数吗？

<!--en:477fa8f6-->
1. **Lagrange 乘子与 Rayleigh 商**。设 $\mathbf{A}$ 为对称 $n \times n$ 矩阵。在约束 $g(\mathbf{x}) = \|\mathbf{x}\|^2 = 1$ 下最大化 $f(\mathbf{x}) = \mathbf{x}^\top\mathbf{A}\mathbf{x}$。
    1. 写出 Lagrange 条件并证明它写作 $\mathbf{A}\mathbf{x} = \mu\mathbf{x}$：每个约束临界点都是单位特征向量，其乘子正是特征值。
    1. 证明在每个约束临界点处均有 $f(\mathbf{x}) = \mu$。为什么约束最大值必然存在？由此推出最大值为 $\lambda_{\max}(\mathbf{A})$，最小值为 $\lambda_{\min}(\mathbf{A})$。
    1. 对 $\mathbf{A} = \left(\begin{smallmatrix} 2 & 1 \\ 1 & 2 \end{smallmatrix}\right)$ 求极大值点、极小值点及其函数值，并在一个极大值点处验证通过该点的 $f$ 的等值面与单位圆相切。
    1. $g(\mathbf{x}) = \|\mathbf{x}\|^2$ 在单位球面的每一点满足 Lagrange 命题的哪条假设？现在在约束 $\|\mathbf{x}\|^2 = 0$ 下最小化线性函数 $\mathbf{c}^\top\mathbf{x}$（$\mathbf{c} \neq \mathbf{0}$）。极小值点是什么？为什么在该点不存在满足 $\nabla f = \mu\nabla g$ 的乘子 $\mu$？
   :exlabel:`ex_mdl-multivariable-calculus-rayleigh`

<!--en:a8c7d176-->
[讨论](https://d2l.discourse.group/t/413)

<!--en:1ac47d7c-->
[讨论](https://d2l.discourse.group/t/1090)

<!--en:f7019250-->
[讨论](https://d2l.discourse.group/t/1091)

<!--en:f7019250-2-->
[讨论](https://d2l.discourse.group/t/1091)

<!--en:f2a77a06-->
多元微积分<br>**偏导数 · 梯度 · 方向导数 · 等值面 · Hessian 矩阵 · 临界点 · Lagrange 乘子**

<!--en:deb05fe5-->
::: {.slide title="跨百万权重的联合参数移动"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:f565375c-->
- **从坐标切片到联合步长**：梯度下降同时将全部 $N = 10^6$ 个权重更新 $\boldsymbol{\epsilon} \in \mathbb{R}^N$。

<!--en:6b5f5e37-->
- **用一个向量刻画一阶斜率**：列向量**梯度** $\nabla_{\mathbf{w}}\ell$ 通过 $\boldsymbol{\epsilon}\cdot\nabla_{\mathbf{w}}\ell$ 预测任意微小联合移动，并指向最速上升方向。

<!--en:720887e0-->
- **用一个矩阵刻画曲面曲率**：对称 **Hessian 矩阵** $\mathbf{H}_\ell$ 捕捉各方向的弯曲程度，并区分极小值点与鞍点。

<!--en:242317d8-->
::: {.slide title="偏导数与对数求和指数基准例"}

<!--en:965259cb-->
[坐标切片]{.kicker}

<!--en:57a9f6f1-->
- **坐标切片导数**：冻结除 $w_i$ 外的所有坐标即定义偏导数 $\partial\ell/\partial w_i$。

<!--en:cf40847b-->
- **对数求和指数 $f(x, y) = \log(e^x + e^y)$**：$\frac{\partial f}{\partial x} = \frac{e^x}{e^x+e^y}$ 与 $\frac{\partial f}{\partial y} = \frac{e^y}{e^x+e^y}$ 构成概率向量 $\mathbf{p} = \operatorname{softmax}(x, y)$。

<!--en:34153e63-->
- **在 $(0, \log 2)$ 处**：$f = \log 3$ 且 $\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$。

<!--en:619a6ab1-->
::: {.slide title="多元可微性与梯度"}

<!--en:2e3fe40a-->
[一阶线性模型]{.kicker}

<!--en:e28c9c4b-->
- **多元可微性**：$\ell(\mathbf{w} + \boldsymbol{\epsilon}) = \ell(\mathbf{w}) + \boldsymbol{\epsilon}\cdot\nabla_{\mathbf{w}}\ell(\mathbf{w}) + o(\|\boldsymbol{\epsilon}\|)$。

<!--en:980d5a1e-->
- **偏导数如何唯一确定线性映射**：沿 $\boldsymbol{\epsilon} = h\mathbf{e}_i$ 探测迫使 $\Lambda(\mathbf{e}_i) = \partial\ell/\partial w_i$，从而 $\Lambda(\boldsymbol{\epsilon}) = \sum_i \epsilon_i \frac{\partial\ell}{\partial w_i}$。

<!--en:0f527002-->
- **在 $(0, \log 2)$ 处的联合预测**：步长 $\boldsymbol{\epsilon} = (0.01, -0.03)$ 预测 $\Delta f \approx \tfrac{1}{3}(0.01) + \tfrac{2}{3}(-0.03) = -0.01667$。

<!--en:2ed3f7f0-->
::: {.slide title="为什么仅有偏导数并不充分"}

<!--en:2287b2d2-->
[可微性陷阱]{.kicker}

<!--en:31485fc9-->
- **病态山脊 $f(x, y) = \frac{2xy}{x^2+y^2}$（$f(0,0)=0$）**：沿两条坐标轴恒为零（$\partial_x f(0,0) = \partial_y f(0,0) = 0$），但沿对角线 $y = x \neq 0$ 恒等于 $1$。

<!--en:9897e685-->
- **$C^1$ 充分条件**：若所有偏导数在 $\mathbf{w}$ 的邻域内存在且在 $\mathbf{w}$ 处**连续**，则 $\ell$ 必在 $\mathbf{w}$ 处可微。

<!--en:041912a5-->
::: {.slide title="数值检验：线性误差按 O(‖ε‖²) 衰减"}

<!--en:1b718c47-->
[数值验证]{.kicker}

<!--en:68524fd6-->
可微性只承诺线性近似误差为 $o(\|\boldsymbol{\epsilon}\|)$，但对于对数求和指数这类光滑函数，将步长 $\boldsymbol{\epsilon} = (0.01, -0.03)$ 缩小十倍会使误差缩小一百倍：

<!--en:6487f384-->
当 $\|\boldsymbol{\epsilon}\| = 3.2 \times 10^{-2}$ 时，线性模型误差为 $1.786 \times 10^{-4}$；将 $\|\boldsymbol{\epsilon}\|$ 缩小 $10\times$ 和 $100\times$ 后，误差分别降至 $1.779 \times 10^{-6}$ 与 $1.778 \times 10^{-8}$，展现出二次的 $O(\|\boldsymbol{\epsilon}\|^2)$ 误差衰减。

<!--en:c81fbf5f-->
::: {.slide title="方向导数：沿任意射线的斜率"}

<!--en:4d2b930e-->
[梯度的投影]{.kicker}

<!--en:3328504c-->
- **方向导数公式**：对任意单位向量 $\mathbf{u}$（$\|\mathbf{u}\|_2 = 1$），有 $D_{\mathbf{u}}\ell(\mathbf{w}) = \lim_{h \to 0}\frac{\ell(\mathbf{w}+h\mathbf{u})-\ell(\mathbf{w})}{h} = \mathbf{u}\cdot\nabla_{\mathbf{w}}\ell(\mathbf{w})$。

<!--en:47c9c10f-->
- **在 $(0, \log 2)$ 处以 $\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$ 考察三条射线**：
  - 平移射线 $(1, 1)/\sqrt{2}$ 给出 $+1/\sqrt{2} \approx +0.707$。
  - 最速下降方向 $-(1, 2)/\sqrt{5}$ 给出 $-\sqrt{5}/3 \approx -0.745$。
  - 等值线切向 $(2, -1)/\sqrt{5}$ 给出 $0$。

<!--en:2b09798f-->
::: {.slide title="由 Cauchy–Schwarz 不等式推导最速下降"}

<!--en:106df48d-->
[一阶优化]{.kicker}

<!--en:f33723a9-->
- **方向斜率的 Cauchy–Schwarz 界**：对任意单位向量 $\mathbf{v}$（$\|\mathbf{v}\|_2 = 1$），有
  $$-\|\nabla \ell\|_2 \le \mathbf{v} \cdot \nabla \ell \le \|\nabla \ell\|_2$$

<!--en:c5c10359-->
- **唯一的最速方向**：上界唯一地在 $\mathbf{v} = +\nabla \ell / \|\nabla \ell\|_2$（最速上升）处取到，下界唯一地在 $\mathbf{v} = -\nabla \ell / \|\nabla \ell\|_2$（最速下降）处取到。

<!--en:650d5635-->
- **范数依赖性（SGD 与 Adam）**：“最速”取决于约束步长的范数：在 $\ell_\infty$ 盒约束 $\|\mathbf{v}\|_\infty \le 1$ 下，最速下降步为逐坐标的 $-\operatorname{sign}(\nabla \ell)$，这与 Adam 的归一化更新非常相似。

<!--en:180fe76d-->
::: {.slide title="梯度垂直于等值面"}

<!--en:33e43f76-->
[等值线几何]{.kicker}

<!--en:a4a0c32b-->
- **经由等值面曲线的证明**：对位于 $\{\ell(\mathbf{x}) = c\}$ 内且满足 $\boldsymbol{\gamma}(0) = \mathbf{x}$、速度 $\mathbf{v} = \boldsymbol{\gamma}'(0)$ 的任意曲线 $\boldsymbol{\gamma}(t)$，对 $\ell(\boldsymbol{\gamma}(t)) = c$ 求导得 $0 = \mathbf{v}\cdot\nabla\ell(\mathbf{x})$。

<!--en:5a4c17df-->
- **对数求和指数在 $(0, \log 2)$ 处的检验**：等值线 $e^x + e^y = 3$ 的切向量 $\mathbf{v} = (e^y, -e^x) = (2, -1)$ 与 $\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$ 正交。

<!--en:ad11918a-->
::: {.slide title="损失曲面的切平面"}

<!--en:d3267e4f-->
[曲面线性化]{.kicker}

<!--en:5c66016f-->
- **线性近似的图像**：从一阶展开中略去 $o(\|\mathbf{x} - \mathbf{x}_0\|)$ 余项，即定义曲面 $z = f(\mathbf{x})$ 在 $\mathbf{x}_0$ 处的**切平面**：
  $$z = f(\mathbf{x}_0) + \nabla f(\mathbf{x}_0) \cdot (\mathbf{x} - \mathbf{x}_0)$$

<!--en:7fcb4898-->
- **三维曲面法向量与二维等值线法向量**：将平面改写为 $\nabla f(\mathbf{x}_0) \cdot (\mathbf{x} - \mathbf{x}_0) - (z - f(\mathbf{x}_0)) = 0$，可见 $[\nabla f(\mathbf{x}_0), -1]^\top$（或 $[-\nabla f(\mathbf{x}_0), 1]^\top$）是 $(\mathbf{x}, z)$ 空间中切平面的法向量。

<!--en:fa432f02-->
- **水平切片**：将该三维法向量投影到底平面会丢弃 $z$ 分量，剩下的 $\nabla f(\mathbf{x}_0)$ 正是等值线的法向量。

<!--en:b49993f4-->
::: {.slide title="临界点与全局存在性检验"}

<!--en:1bcd4dc3-->
[一阶最优性]{.kicker}

<!--en:753637cc-->
- **临界点（$\nabla f(\mathbf{x}_0) = \mathbf{0}$）**：对 $\psi(x, y) = x e^{-x^2 - y^2}$，令 $\nabla\psi = \mathbf{0}$ 迫使 $y = 0$ 且 $x = \pm 1/\sqrt{2}$（$\psi \approx \mp 0.4289$）。

<!--en:20d50000-->
- **为何必须做全局检验**：仅凭 $\nabla f = \mathbf{0}$ 不能证明极小值存在（例如 $x^3$ 在 $0$ 处）。

<!--en:b841664c-->
- **紧圆盘界**：在半径 $R = 2$ 之外有 $|\psi| \le 2e^{-4} < 0.04$，因此极值定理认证 $(-1/\sqrt{2}, 0)$ 为全局极小值点。

<!--en:dad70a1a-->
::: {.slide title="Hessian 矩阵与对数求和指数的曲率"}

<!--en:c0496c30-->
[二阶偏导数]{.kicker}

<!--en:3e5b35a0-->
- **Hessian 矩阵元素**：$[\mathbf{H}_f(\mathbf{x})]_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}(\mathbf{x})$ 度量第 $j$ 个斜率沿第 $i$ 轴的变化速率。

<!--en:135dcc7e-->
- **对数求和指数的 Hessian 矩阵**：对 $p_i = e^{x_i}/\sum_k e^{x_k}$ 再次求导得到 $\mathbf{H}_f(\mathbf{x}) = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$。

<!--en:b190d2df-->
- **在 $(0, \log 2)$ 处的谱**：沿 $(1, 1)^\top$（平坦平移射线）特征值为 $0$，沿 $(1, -1)^\top$ 特征值为 $\tfrac{4}{9}$。

<!--en:02a899d7-->
::: {.slide title="Hessian 矩阵的对称性：Clairaut–Schwarz 定理"}

<!--en:eb70e62e-->
[混合偏导数]{.kicker}

<!--en:4f61e472-->
- **Clairaut–Schwarz 定理**：当混合偏导数 $\partial^2_{ij}f$ 与 $\partial^2_{ji}f$ 在 $\mathbf{x}$ 处连续时二者相等，因此 $\mathbf{H}_f(\mathbf{x}) = \mathbf{H}_f(\mathbf{x})^\top$。

<!--en:e775a1aa-->
- **对称二阶差分证明**：两种求导次序都是同一个关于 $i \leftrightarrow j$ 对称的四角比值 $\Delta_h$ 的极限。

<!--en:57e24984-->
- **谱定理的回报**：每个 $C^2$ 函数的 Hessian 矩阵都拥有实特征值与标准正交特征基。

<!--en:eb0abae3-->
::: {.slide title="多元二阶泰勒展开"}

<!--en:88aa9790-->
[二次近似]{.kicker}

<!--en:3d4f3430-->
- **一维切片归约（$\varphi(t) = f(\mathbf{x}_0 + t\boldsymbol{\delta})$）**：$\varphi'(t) = \nabla f\cdot\boldsymbol{\delta}$ 且 $\varphi''(t) = \boldsymbol{\delta}^\top\mathbf{H}_f\boldsymbol{\delta}$。

<!--en:82879b0a-->
- **精确 Lagrange 形式**：存在线段上的点 $\boldsymbol{\xi}$ 使得 $f(\mathbf{x}_0 + \boldsymbol{\delta}) = f(\mathbf{x}_0) + \nabla f(\mathbf{x}_0)\cdot\boldsymbol{\delta} + \tfrac{1}{2}\boldsymbol{\delta}^\top\mathbf{H}_f(\boldsymbol{\xi})\boldsymbol{\delta}$。

<!--en:8fe5c80c-->
- **局部二次碗面**：用 $\mathbf{H}_f(\mathbf{x}_0)$ 替换 $\mathbf{H}_f(\boldsymbol{\xi})$ 仅留下 $o(\|\boldsymbol{\delta}\|^2)$ 余项（对 $C^3$ 函数为 $O(\|\boldsymbol{\delta}\|^3)$）。

<!--en:9b515222-->
::: {.slide title="用 Hessian 矩阵预测线性模型的差距"}

<!--en:fc917b85-->
[二阶精度]{.kicker}

<!--en:63962d6f-->
对位于 $(0, \log 2)$ 的对数求和指数函数施加步长 $\boldsymbol{\epsilon} = (0.01, -0.03)$，二次项 $\tfrac{1}{2}\boldsymbol{\epsilon}^\top \mathbf{H}_f \boldsymbol{\epsilon} = \tfrac{1}{9}(\epsilon_1 - \epsilon_2)^2$ $= \tfrac{1}{9}(0.04)^2$ $\approx 1.7778 \times 10^{-4}$ 将实测差距 $1.786 \times 10^{-4}$ 准确预测到了两位有效数字（误差在 0.5% 以内）：

<!--en:0c325ce8-->
真实差距与 $\tfrac{1}{2}\boldsymbol{\epsilon}^\top \mathbf{H}_f \boldsymbol{\epsilon}$ 之间微小的残差（$\approx 8 \times 10^{-7}$）是三阶 $O(\|\boldsymbol{\epsilon}\|^3)$ 泰勒项，当 $\|\boldsymbol{\epsilon}\|$ 缩小十倍时它会缩小一千倍。

<!--en:a055ef9d-->
::: {.slide title="弯曲曲面及其泰勒碗面的可视化"}

<!--en:a5996e51-->
[三维二次拟合]{.kicker}

<!--en:208711af-->
- **$\psi(x, y) = x e^{-x^2 - y^2}$ 在 $(-1, 0)$ 处的二次模型**：由 $\psi(-1, 0) = -e^{-1}$、$\nabla \psi(-1, 0) = (-e^{-1}, 0)^\top$ 与 $\mathbf{H}_\psi(-1, 0) = 2e^{-1}\mathbf{I}$，二阶泰勒二次式为：
  $$q(x, y) = e^{-1}\bigl(-1 - (x + 1) + (x + 1)^2 + y^2\bigr)$$

<!--en:e4142b94-->
- **几何吻合**：在 $(-1, 0)$ 附近，曲面 $z = \psi(x, y)$（蓝色）与其泰勒抛物面 $z = q(x, y)$（橙色）在函数值、梯度与曲率上均一致。

<!--en:568bfc03-->
::: {.slide title="验证泰勒碗面的三阶余项标度律"}

<!--en:8283c3dc-->
[三阶余项]{.kicker}

<!--en:06e1dc4b-->
在距 $(-1, 0)$ 偏移 $(-1 + d, d)$ 处求值 $\psi(x, y)$ 及其二阶二次近似 $q(x, y)$，证实余项按 $O(d^3)$ 标度：

<!--en:e8bd4623-->
将坐标步长 $d$ 从 $0.05$ 加倍至 $0.10$，差距 $|\psi - q|$ 增大到接近 $8 = 2^3$ 倍（$0.000119 \to 0.000921$）。每一步直接跳到该局部二次模型的极小值点，就是多元牛顿法。

<!--en:2b9d7c63-->
::: {.slide title="基于特征值的二阶导数检验"}

<!--en:4115ea21-->
[临界点分类]{.kicker}

<!--en:df1d8a8c-->
在临界点 $\nabla f(\mathbf{x}_0) = \mathbf{0}$ 处，将 $\mathbf{v}$ 在对称 Hessian 矩阵 $\mathbf{H} = \mathbf{H}_f(\mathbf{x}_0)$ 的标准正交特征基 $\{(\lambda_i, \mathbf{q}_i)\}$ 下展开，可将二次型对角化：

<!--en:b6fb7f74-->
**命题（$\nabla f(\mathbf{x}_0) = \mathbf{0}$ 处的二阶最优性条件）**：

<!--en:f1a17e96-->
1. **局部极小值点的必要条件**：若 $\mathbf{x}_0$ 是局部极小值点，则 $\mathbf{H} \succeq 0$（所有 $\lambda_i \ge 0$）。

<!--en:5437e4c3-->
2. **严格局部极小值点的充分条件**：若 $\mathbf{H} \succ 0$（所有 $\lambda_i > 0$），则对微小 $\boldsymbol{\delta} \ne \mathbf{0}$ 有 $f(\mathbf{x}_0 + \boldsymbol{\delta}) - f(\mathbf{x}_0) \ge \tfrac{1}{4}\lambda_{\min}\|\boldsymbol{\delta}\|^2 > 0$，因此 $\mathbf{x}_0$ 是严格局部极小值点（若 $\mathbf{H} \prec 0$，则为严格局部极大值点）。

<!--en:050c2b4f-->
3. **鞍点**：若 $\mathbf{H}$ 同时具有严格正特征值与严格负特征值，则 $f$ 沿正特征向量上升、沿负特征向量下降，因此 $\mathbf{x}_0$ 是**鞍点**。

<!--en:e1914550-->
::: {.slide title="临界点处的四种曲率形态"}

<!--en:b8d63b39-->
[几何分类]{.kicker}

<!--en:bf2979a1-->
- **(a) $\mathbf{H} \succ 0$（局部极小值点）**：所有特征值均为正（$\psi$ 在 $(-1/\sqrt{2}, 0)$ 处）；等值线为椭圆，且 $-\mathbf{H}\mathbf{v}$ 指向内部。

<!--en:9688b44b-->
- **(b) $\mathbf{H} \prec 0$（局部极大值点）**：所有特征值均为负（$\psi$ 在 $(+1/\sqrt{2}, 0)$ 处）；曲面沿所有方向向下弯曲。

<!--en:cc85f50d-->
- **(c) 不定 $\mathbf{H}$（鞍点）**：特征值异号（$x^4 + y^4 - 4xy$ 在 $\mathbf{0}$ 处有 $\lambda = \pm 4$）；双曲等值线沿一轴流入、沿另一轴流出。

<!--en:92161b68-->
- **(d) 奇异半定 $\mathbf{H}$（无法定论）**：零特征值将主导权留给高阶项（$x^2 + y^4$ 是极小值点，$x^2 - y^4$ 是鞍点，但两者在原点均有 $\mathbf{H}(\mathbf{0}) = \operatorname{diag}(2, 0)$）。

<!--en:2ab5fd70-->
::: {.slide title="数值分类与平坦方向陷阱"}

<!--en:de9e7a8c-->
[有限差分 Hessian 矩阵]{.kicker}

<!--en:c3d2a13b-->
通过中心二阶差分计算 $2 \times 2$ Hessian 矩阵并按特征值分类临界点时，需要设定正的零容差 `tol`，以免将平坦四次方向上的有限差分截断误差误判为真实曲率：

<!--en:27a54583-->
对于谷底函数 $x^2 + y^4$ 在 $(0, 0)$ 处，真实的二阶偏导数 $\partial_{yy} f(0, 0)$ 为 $0$，但步长 $h = 10^{-4}$ 的有限差分返回 $2h^2 = 2 \times 10^{-8} > 0$。设置 `tol=1e-6` 恰当地将二阶检验标记为**无法定论**。

<!--en:22b609ce-->
::: {.slide title="为何高维地形由鞍点主导"}

<!--en:35911c1c-->
[随机矩阵理论]{.kicker}

<!--en:4684577f-->
- **随机 Hessian 矩阵的特征值排斥**：在 $n$ 维空间中，局部极小值点需要全部 $n$ 个特征值为正。对 GOE 随机对称矩阵，有 $P(\mathbf{H} \succ 0) \sim \exp(-\frac{\ln 3}{4}n^2) \ll 2^{-n}$。

<!--en:2c53a462-->
- **损失与指标（Dauphin et al., 2014）**：高损失临界点绝大多数是鞍点（负特征值 $\lambda_i$ 比例较高），而局部极小值点集中在接近全局最小损失的底部。

<!--en:4cd049ec-->
::: {.slide title="约束优化与 Lagrange 乘子"}

<!--en:ef374ef9-->
[约束曲面]{.kicker}

<!--en:3dc97455-->
- **将 $\mathbf{x}$ 限制在 $\{g(\mathbf{x}) = c\}$ 上**：在约束局部最优点 $\mathbf{x}^\star$ 处，沿约束曲面任意切向 $\mathbf{v}$ 的移动都必须使 $f$ 产生零一阶变化，即 $\mathbf{v} \cdot \nabla f(\mathbf{x}^\star) = 0$。

<!--en:289f71f3-->
- **相切处梯度共线**：由于 $\nabla g(\mathbf{x}^\star) \ne \mathbf{0}$ 垂直于约束曲面，所有与 $\nabla g(\mathbf{x}^\star)$ 正交的向量也与 $\nabla f(\mathbf{x}^\star)$ 正交，从而迫使 **Lagrange 条件**成立：
  $$\nabla f(\mathbf{x}^\star) = \mu\,\nabla g(\mathbf{x}^\star)$$

<!--en:319f81f9-->
- **示例（在 $xy = 1$ 上 $\min x^2 + y^2$）**：$(2x, 2y) = \mu(y, x)$ 结合 $xy = 1$ 得 $\mu = 2$，最近点为 $\pm(1, 1)$，平方距离为 $2$。

<!--en:ba3d41c5-->
::: {.slide title="概念检验：多元微积分"}

<!--en:b6d9a92f-->
[检验理解]{.kicker}

<!--en:2102d872-->
检验你对方向导数、Hessian 矩阵特征值与 Lagrange 乘子的理解：

<!--en:f9c4ee5f-->
1. **方向导数与等值面**：在 $(0, \log 2)$ 处，对数求和指数函数的梯度为 $\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$。在所有单位向量 $\mathbf{u}$ 中，方向导数 $D_{\mathbf{u}}f$ 的最大可能值是多少？沿哪个单位向量 $\mathbf{u}$ 取到？

<!--en:44261c89-->
2. **Hessian 矩阵分类**：设 $\nabla f(\mathbf{x}_0) = \mathbf{0}$ 且 $\mathbf{H}_f(\mathbf{x}_0) = \begin{bmatrix} 1 & 3 \\ 3 & 1 \end{bmatrix}$。$\mathbf{x}_0$ 是局部极小值点、局部极大值点还是鞍点？

<!--en:37c65462-->
3. **最大熵的 Lagrange 乘子**：在约束 $g(\mathbf{p}) = \sum_i p_i = 1$ 下最大化 $\mathbf{z} \cdot \mathbf{p} - \sum_i p_i \log p_i$ 得到 $z_i - \log p_i - 1 = \mu$。哪个概率分布 $\mathbf{p}^\star$ 是该方程的解？

<!--en:557b98b6-->
**解答**：

<!--en:d4e69fb7-->
1. 由 Cauchy–Schwarz 不等式，最大方向导数为 $\|\nabla f\|_2 = \sqrt{(1/3)^2 + (2/3)^2} = \sqrt{5}/3 \approx 0.745$，沿 $\mathbf{u} = \nabla f / \|\nabla f\|_2 = \frac{1}{\sqrt{5}}(1, 2)^\top$ 取到。

<!--en:a0acc007-->
2. $\mathbf{H}_f(\mathbf{x}_0)$ 的迹为 $2$，行列式为 $1 - 9 = -8 < 0$（特征值为沿 $(1,1)^\top$ 的 $\lambda_1 = 4 > 0$ 与沿 $(1,-1)^\top$ 的 $\lambda_2 = -2 < 0$）。由于特征值异号，尽管对角元素均为正，$\mathbf{x}_0$ 仍是**鞍点**。

<!--en:53acb240-->
3. 解 $z_i - \log p_i - 1 = \mu$ 得 $p_i = e^{z_i - 1 - \mu} \propto e^{z_i}$；归一化使 $\sum_i p_i = 1$ 即得 **softmax** 分布 $p_i^\star = e^{z_i} / \sum_k e^{z_k}$。

<!--en:7555a790-->
::: {.slide title="小结：多元微积分工具箱"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:3eff081a-->
| 数学对象 / 法则 | 公式与条件 | 几何与深度学习解释 |

<!--en:23f07d28-->
| **多元线性模型** | $\ell(\mathbf{w}+\boldsymbol{\epsilon}) = \ell(\mathbf{w}) + \boldsymbol{\epsilon}\cdot\nabla_{\mathbf{w}}\ell(\mathbf{w}) + o(\|\boldsymbol{\epsilon}\|)$ | 偏导数连续（$C^1$）时成立；预测联合权重移动 |

<!--en:1b16d638-->
| **方向导数** | $D_{\mathbf{u}}\ell(\mathbf{w}) = \mathbf{u} \cdot \nabla_{\mathbf{w}}\ell(\mathbf{w})$（$\|\mathbf{u}\|_2 = 1$） | 沿射线 $\mathbf{u}$ 的瞬时斜率；介于 $[-\|\nabla\ell\|_2, +\|\nabla\ell\|_2]$ |

<!--en:68cf66de-->
| **最速下降与等值线** | $\mathbf{u}^\star = -\nabla\ell / \|\nabla\ell\|_2$；$\mathbf{v}_{\text{tangent}} \cdot \nabla\ell = 0$ | $-\nabla\ell$ 垂直于等值面 $\{\ell = c\}$ 指向下坡方向 |

<!--en:5ccef131-->
| **对称 Hessian 矩阵 $\mathbf{H}_f$** | $[\mathbf{H}_f]_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j} = \frac{\partial^2 f}{\partial x_j \partial x_i}$ | 刻画曲面曲率；对数求和指数满足 $\mathbf{H} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ |

<!--en:d9329394-->
| **二阶泰勒模型** | $f(\mathbf{x}_0+\boldsymbol{\delta}) \approx f(\mathbf{x}_0) + \nabla f\cdot\boldsymbol{\delta} + \tfrac{1}{2}\boldsymbol{\delta}^\top\mathbf{H}_f\boldsymbol{\delta}$ | 局部二次碗面；解释切平面的 $O(\|\boldsymbol{\delta}\|^2)$ 误差 |

<!--en:0045b466-->
| **二阶导数检验** | 在 $\nabla f(\mathbf{x}_0)=\mathbf{0}$ 处 $\mathbf{v}^\top\mathbf{H}\mathbf{v} = \sum_i \lambda_i (\mathbf{q}_i^\top\mathbf{v})^2$ | $\lambda_i > 0 \Rightarrow$ 严格极小；$\lambda_i < 0 \Rightarrow$ 严格极大；异号 $\Rightarrow$ 鞍点 |

<!--en:5a5a07b6-->
| **Lagrange 乘子** | 在 $g(\mathbf{x}) = c$ 上 $\nabla f(\mathbf{x}^\star) = \mu\,\nabla g(\mathbf{x}^\star)$ | $f$ 的等值面与约束曲面相切（$\nabla g(\mathbf{x}^\star) \ne \mathbf{0}$） |
