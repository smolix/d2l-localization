<!--en:5ed86b2f-->
# 微积分

<!--en:4220625a-->
在古希腊，阿基米德通过向圆内接边数不断增加（$n \to \infty$）的正多边形来计算圆的面积（:numref:`fig_circle_area`）：随着三角形越来越窄，它们的高趋近于 $r$，底边总和趋近于圆周长 $2\pi r$，从而给出面积 $\frac{1}{2} r (2\pi r) = \pi r^2$。在微小步长的极限下用简单的线性片段逼近弯曲量，正是积分学与*微分学*共同的根基。

<!--en:6972b253-->
![圆内接正 4、5、6、8 边形。随着边数增加，多边形的面积趋近于圆的面积。](../img/polygon-circle.svg)

<!--en:4737c3fd-->
在深度学习中，微分学是*优化*的引擎。训练模型意味着调整参数，以最小化衡量模型拟合训练样本好坏程度的标量损失函数。面对数百万乃至数十亿个参数，逐一试探每个参数在每次更新时都需要数百万次前向传播。相反，*导数*给出了损失随每个参数变化的瞬时速率；将所有偏导数汇集而成的*梯度*向量指明了最速上升方向；而*链式法则*则能在单次反向传播中跨越多层嵌套组合出全部梯度。

<!--en:5fdcc53c-->
本节借助一个规模小到每个数字都能手工验算的贯穿线性回归示例，依次展开导数、梯度与链式法则。在 :numref:`sec_autograd` 中，我们将看到深度学习框架如何对任意程序自动完成这些计算。

<!--en:da5733be-->
## 导数

<!--en:410f022f-->
### 作为极限的导数

<!--en:c07f7586-->
假设一个单参数模型对每个样本都预测常数 $w$，我们在标签分别为 $1$、$1$ 和 $0$ 的三个训练样本上评估它。将平方误差求和得到

<!--en:1f3f0fd4-->
在 $w = 1$ 处，损失为 $L(1) = 1$：

<!--en:49143084-->
为了观察 $L(w)$ 对微小扰动 $h \neq 0$ 的响应，我们在 $h$ 从 $10^{-1}$ 缩小到 $10^{-5}$ 时计算差商 $\frac{L(1+h) - L(1)}{h}$：

<!--en:4dbac01b-->
展开 $L(1+h) = 1 + 2h + 3h^2$ 可见，当 $h \to 0$ 时 $\frac{L(1+h) - L(1)}{h} = 2 + 3h \to 2$。形式化地，对于 $f: \mathbb{R} \rightarrow \mathbb{R}$，$f$ 在 $x$ 处的*导数*定义为极限

<!--en:8965ea4d-->
从几何上看，差商是过点 $P = (x, f(x))$ 与 $Q = (x+h, f(x+h))$ 的*割线*斜率；当 $h \to 0$ 时，割线旋转为点 $P$ 处的*切线*，其斜率为 $f'(x)$（:numref:`fig_calc_secant_tangent`）。

<!--en:fc6c518d-->
![差商 $(f(x+h)-f(x))/h$ 是过 $P$ 和 $Q$ 的割线斜率。当 $h \to 0$ 时，$Q$ 沿曲线滑向 $P$，割线变为 $P$ 处的切线，其斜率为 $f'(x)$。](../img/calculus-secant-tangent.svg)

<!--en:440f161e-->
并非所有函数都处处可微：$|x|$ 在 $x = 0$ 处有一个尖角（左侧斜率为 $-1$，右侧斜率为 $+1$）。更糟的是，离散分类准确率几乎处处平坦（$f'(x) = 0$），仅在预测翻转处发生不连续跳变，无法提供梯度信号。正因如此，训练分类器时要改为最小化交叉熵等平滑代理损失（:numref:`fig_calc_surrogate`）。

<!--en:0c1ae89c-->
![0–1 误差（预测错误为 $1$，正确为 $0$）与平滑代理损失随得分 $z$（分类正确时为正）的变化曲线。0–1 误差在跳变点两侧都是平的，斜率不提供任何信息；代理损失处处向下倾斜，明确指示参数应朝哪个方向移动。](../img/calculus-surrogate-loss.svg)

<!--en:f6f622c0-->
### 微分法则

<!--en:7edc5a78-->
给定 $y = f(x)$，我们记 $f'(x) = y' = \frac{dy}{dx} = \frac{df}{dx} = \frac{d}{dx} f(x) = Df(x)$。常见初等函数的导数为

<!--en:d202ca95-->
可微函数 $f, g$ 的组合满足

<!--en:91fc6fb9-->
:numref:`fig_calc_product_rule` 通过边长为 $f(x) \times g(x)$ 的矩形面积直观展示了乘积法则（完整证明见 :numref:`sec_mdl-single_variable_calculus`）。将这些法则应用于 $L(w) = 3w^2 - 4w + 2$，立即得到 $L'(w) = 6w - 4$，因此 $L'(1) = 2$。

<!--en:05e15158-->
![以矩形面积理解乘积法则。当 $x$ 增加 $h$ 时，两条边 $f(x)$ 与 $g(x)$ 分别增加约 $f'(x) h$ 与 $g'(x) h$，面积增加两个细长条外加一个面积为 $f'(x) g'(x) h^2$ 的角块；当 $h$ 很小时该角块可忽略不计。](../img/calculus-product-rule.svg)

<!--en:aa98099f-->
### 一阶线性近似与极小值

<!--en:ecac162d-->
将 $\frac{f(x+h) - f(x)}{h} \approx f'(x)$ 两边同乘 $h$，得到*一阶线性近似*

<!--en:973eeb45-->
由于 $L'(1) = 2 > 0$，减小 $w$ 可以降低损失。取步长 $\eta = 0.1$ 沿导数反方向更新 $w \leftarrow w - \eta L'(w)$，将 $w$ 从 $1$ 移至 $1 - 0.1(2) = 0.8$，损失 $L$ 从 $1$ 降至 $L(0.8) = 0.72$，与切线预测值 $1 + 2(-0.2) = 0.60$ 十分接近（$0.12$ 的差距来自被忽略的二次曲率项 $3h^2$）。在任意光滑局部极小值处，切线必为水平（$f'(x) = 0$）；令 $L'(w) = 6w - 4 = 0$ 即得唯一全局极小值点 $w^* = 2/3$，恰好是三个标签 $1, 1, 0$ 的样本均值。

<!--en:4658ee63-->
## 偏导数与梯度

<!--en:7133f178-->
### 偏导数

<!--en:74b944d0-->
现在为这三个样本配上标量输入 $0$、$1$ 和 $2$（对应标签 $1$、$1$ 和 $0$），并拟合仿射直线 $w_1 + w_2 \cdot \textrm{input}$：

<!--en:7dbf47ff-->
对于多元函数 $y = f(x_1, \ldots, x_n)$，关于 $x_i$ 的*偏导数*在固定其余所有变量不变的前提下，仅扰动第 $i$ 个坐标：

<!--en:279daf91-->
在 $(w_1, w_2) = (1, 0)$ 处，固定 $w_2 = 0$ 得到 $L(w_1, 0) = 3w_1^2 - 4w_1 + 2$，因此 $\frac{\partial L}{\partial w_1}(1, 0) = 2$；固定 $w_1 = 1$ 得到 $L(1, w_2) = 5w_2^2 + 4w_2 + 1$，导数为 $10w_2 + 4$，因此 $\frac{\partial L}{\partial w_2}(1, 0) = 4$（:numref:`fig_calc_partial_slices`）。

<!--en:991c3fdd-->
![直线模型在 $\mathbf{w} = (1, 0)$（黑点）附近的损失 $L(w_1, w_2)$。固定 $w_2 = 0$ 截出橙色曲线（即常数模型的损失）；固定 $w_1 = 1$ 截出绿色曲线。它们在黑点处的切线（虚线）斜率分别为 $\partial L / \partial w_1 = 2$ 与 $\partial L / \partial w_2 = 4$。](../img/calculus-partial-slices.svg)

<!--en:4716713d-->
写成矩阵–向量形式（:numref:`sec_linear-algebra`），将每个样本写作 $\mathbf{X}$ 的一行 $(1, \textrm{input}_i)$，即得

<!--en:29578a16-->
我们可以通过定义 `line_loss(w)` 以及一个有限差分辅助函数 `numerical_gradient(f, w, h=1e-6)`（在 `float64` 下逐个将 `w` 的每个坐标扰动 $h = 10^{-6}$）来数值检验这些偏导数：

<!--en:c3351956-->
在 $\mathbf{w} = (1, 0)$ 处调用 `numerical_gradient(line_loss, w)` 可以在 $O(h) \approx 10^{-6}$ 的截断误差内复现我们的解析偏导数 $(2, 4)$：

<!--en:f69ccbce-->
注意，对 $n$ 个参数，`numerical_gradient` 需要额外计算 $n$ 次 $f$，当 $n = 10^8$ 时这一开销完全无法承受。

<!--en:72af8e7f-->
### 有限差分的数值精度极限

<!--en:94c23282-->
当 $h$ 过小时，有限差分还会遭遇浮点相消问题。在有限精度下（`float64` 的机器精度 $\epsilon \approx 2.2 \times 10^{-16}$，`float32` 为 $\epsilon \approx 1.2 \times 10^{-7}$），两个几乎相等的数相减 $f(x+h) - f(x)$ 会消去高位有效数字（*灾难性相消*），并将 $\sim \epsilon$ 量级的舍入残差除以 $h$。因此*截断误差*（$\propto h$）与*舍入误差*（$\propto \epsilon / h$）彼此抗衡：

<!--en:950c97dc-->
为了比较 64 位 NumPy 运算与深度学习默认使用的 32 位浮点格式，我们将步长网格 `h` 转换为 `float32` 框架张量 `h32`：

<!--en:17a8b425-->
下面我们在 $w = 1$（此处精确导数为 $L'(1) = 2$）处，针对 `float64`（`h`）和 `float32`（`h32`）的全部 $61$ 个步长评估 `quotient_error(loss, 1, 2, ...)`，并叠加截断误差直线 $3h$ 与 `float32` 舍入渐近线 $\epsilon / h$：

<!--en:0937cbaa-->
令 $3h \approx \epsilon / h$ 平衡两项误差，可得最优步长 $h^* \approx \sqrt{\epsilon / 3}$，损失了该浮点格式一半的有效位数（`float64` 在 $h \approx 10^{-8}$ 处取得最佳误差 $\sim 10^{-8}$，`float32` 在 $h \approx 10^{-4}$ 处取得最佳误差 $\sim 10^{-4}$）。基于链式法则的解析微分既避免了 $O(n)$ 的计算代价，又避免了 $\sqrt{\epsilon}$ 的精度损失，从而把 `float64` 有限差分专门留给单元测试中的梯度检验。

<!--en:4f6e3e89-->
### 梯度与最速下降

<!--en:14b6cb3a-->
将 $f: \mathbb{R}^n \to \mathbb{R}$ 的全部 $n$ 个偏导数连结起来，便构成*梯度*向量 $\nabla_{\mathbf{x}} f(\mathbf{x}) = (\frac{\partial f}{\partial x_1}, \ldots, \frac{\partial f}{\partial x_n})^\top$（与 $\mathbf{x}$ 形状一致），它将 :eqref:`eq_calculus-linear-1d` 推广到了同时施加扰动 $\mathbf{h} \in \mathbb{R}^n$ 的情形：

<!--en:5c5f70c8-->
沿单位向量 $\mathbf{d}$（$\|\mathbf{d}\|_2 = 1$）迈出长度为 $t > 0$ 的一步 $\mathbf{h} = t\mathbf{d}$，由 :eqref:`eq_dot_cos` 可得 $f(\mathbf{x} + t\mathbf{d}) - f(\mathbf{x}) \approx t\,\|\nabla f(\mathbf{x})\|\cos\theta$。因此，$\nabla f(\mathbf{x})$ 指向*最速上升*方向（$\theta = 0^\circ$），$-\nabla f(\mathbf{x})$ 指向*最速下降*方向（$\theta = 180^\circ$），且 $\nabla f(\mathbf{x})$ 垂直于经过 $\mathbf{x}$ 的等值面（$\theta = 90^\circ$）（:numref:`fig_calc_gradient_field`）。

<!--en:b4eb400a-->
![直线模型损失 $L(w_1, w_2)$ 的等值线。梯度（红色）垂直于其起点处的等值线并指向上坡方向。从 $\mathbf{w} = (1, 0)$（黑点）出发，学习率 $\eta = 0.1$ 的梯度下降（橙色）沿 $-\nabla L$ 起步——并不直接指向极小值点——而是呈之字形逼近极小值。](../img/calculus-gradient-field.svg)

<!--en:5b0e695d-->
这正是*梯度下降* $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla L(\mathbf{w})$ 的出发点：从 $\mathbf{w} = (1, 0)$ 出发，取学习率 $\eta = 0.1$，一步便移动到 $(1, 0) - 0.1(2, 4) = (0.8, -0.4)$，使损失从 $1.0$ 降至 $0.4$。为什么 :numref:`fig_calc_gradient_field` 中的最速下降会在山谷里呈之字形振荡，而不直指全局极小值 $\mathbf{w}^* = (7/6, -1/2)$？因为“最速”是按单位欧几里得步长 $\|\mathbf{h}\|_2$ 衡量的，而它依赖于各坐标的量纲：拉伸某一特征轴会压扁其等值线，使 $-\nabla L$ 偏离极小值点。正因如此，特征标准化（:numref:`sec_pandas`）与曲率预条件（:numref:`chap_optimization`）在实践中至关重要。

<!--en:dba3e234-->
### 矩阵微积分恒等式

<!--en:48b96484-->
三条向量梯度恒等式（:numref:`sec_mdl-matrix-calculus`）使我们无需展开坐标即可直接对向量表达式求导：

<!--en:43c872a0-->
将 $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2 = \mathbf{w}^\top(\mathbf{X}^\top\mathbf{X})\mathbf{w} - 2(\mathbf{X}^\top\mathbf{y})^\top\mathbf{w} + \mathbf{y}^\top\mathbf{y}$ 展开并应用上述法则，得到

<!--en:67a5b0f2-->
用语言表述，梯度的每个分量等于 $\mathbf{X}$ 对应特征列与残差向量 $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$ 点积的两倍；在最优点 $\nabla L(\mathbf{w}^*) = \mathbf{0}$ 处，预测误差与每一个特征都正交。

<!--en:ce6ecec8-->
## 链式法则

<!--en:6f8e0b0d-->
深度网络将许多嵌套层复合在一起，$y = f_L(f_{L-1}(\cdots f_1(\mathbf{x})\cdots))$；在不展开复合表达式的前提下对其求导，依赖的正是*链式法则*。

<!--en:ec5a11eb-->
对于标量函数 $z = f(u)$ 与 $u = g(x)$，变化率直接相乘：$\frac{dz}{dx} = \frac{dz}{du}\frac{du}{dx}$。更一般地，如果 $z = f(u_1, \ldots, u_m)$ 且每个 $u_j = g_j(x_1, \ldots, x_n)$，则沿每条路径 $x_i \to u_j \to z$ 将变化率相乘，并对所有并行路径求和：

<!--en:04b6fd58-->
其中 $\mathbf{J} \in \mathbb{R}^{m \times n}$ 是 $\mathbf{u}$ 关于 $\mathbf{x}$ 的*雅可比矩阵*，其元素为 $J_{ji} = \frac{\partial u_j}{\partial x_i}$。对于仿射映射 $\mathbf{u} = \mathbf{A}\mathbf{x} - \mathbf{y}$，雅可比矩阵恰好就是 $\mathbf{J} = \mathbf{A}$。

<!--en:c0949c8c-->
一个小型例子值得亲手演算。设 $z = u^2 + v$，其中 $u = x_1 x_2$、$v = x_2^2$，在 $(x_1, x_2) = (1, 2)$ 处求值。输入 $x_2$ 通过两条路径到达 $z$，一条经由 $u$，另一条经由 $v$（:numref:`fig_calc_chain_paths`）。每条路径贡献其局部导数之积，两条路径的贡献相加即得：$\partial z / \partial x_2 = 4 \cdot 1 + 1 \cdot 4 = 8$。

<!--en:02554915-->
![$z = u^2 + v$（其中 $u = x_1 x_2$、$v = x_2^2$）在 $(x_1, x_2) = (1, 2)$ 处的链式法则。每个方框显示变量的值（黑色）以及 $z$ 对它的导数（红色），每条红色箭头携带一个局部导数。导数沿路径相乘，并在两条路径汇合处相加（正如在 $x_2$ 处所见）。](../img/calculus-parallel-dag.svg)

<!--en:f63a3677-->
将我们的直线损失 $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ 拆分为两个阶段，即（1）内层残差 $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$（雅可比矩阵 $\mathbf{J} = \mathbf{X}$）与（2）外层平方范数 $L = \|\mathbf{r}\|^2$（梯度 $\nabla_{\mathbf{r}} L = 2\mathbf{r}$），多元链式法则通过两遍扫描即可还原 $\nabla_{\mathbf{w}} L = \mathbf{X}^\top(2\mathbf{r})$：

<!--en:6936402f-->
*前向传播*计算 $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$ 与 $L = \mathbf{r}^\top\mathbf{r}$；*反向传播*将 $2\mathbf{r}$ 左乘 $\mathbf{X}^\top$，以大约相当于一次前向求值的开销算出关于全部参数的精确梯度。在 :numref:`sec_autograd` 中，我们将这一机械的反向传播过程交给框架的自动微分引擎来完成。

<!--en:30ac03ff-->
## 小结

<!--en:825f904e-->
导数 $f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$ 给出了切线斜率与局部线性近似 $f(x+h) \approx f(x) + f'(x)h$。对于 $f: \mathbb{R}^n \to \mathbb{R}$，梯度 $\nabla_{\mathbf{x}} f(\mathbf{x})$ 汇集了全部偏导数，满足 $f(\mathbf{x}+\mathbf{h}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x})^\top \mathbf{h}$，并指向最速上升方向（垂直于等值面），由此引出梯度下降 $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla L(\mathbf{w})$。有限差分需要 $O(n)$ 次求值且会因灾难性相消损失精度（$\sim \sqrt{\epsilon}$），与之不同，多元链式法则 $\nabla_{\mathbf{x}} z = \mathbf{J}^\top \nabla_{\mathbf{u}} z$ 仅需单次反向扫描即可将精确梯度从损失反向传播至所有参数（*反向传播*）。

<!--en:2294243a-->
## 练习

<!--en:11ffcb1a-->
1. **当底数与指数同时变化时对 $x^x$ 求导**。对于 $x > 0$，考虑函数 $f(x) = x^x$，其中 $x$ 同时出现在底数和指数位置。
    1. 解释为何单独套用幂法则（将指数视作常数得到 $x \cdot x^{x-1} = x^x$）或单独套用指数法则（将底数视作常数得到 $x^x \log x$）都是错误的。
    1. 将表达式改写为 $x^x = e^{x \log x}$，并应用链式法则与乘积法则求 $f'(x)$。注意真实导数恰好是第 1 部分两个朴素答案的*和*；通过对 $g(u, v) = u^v$ 沿 $u = x, v = x$ 应用二元链式法则解释其原因。

<!--en:e70f34e9-->
1. **为何平方误差导出均值而绝对误差导出中位数**。假设单参数模型对带有标量标签 $y_1, \ldots, y_n$ 的 $n$ 个训练样本预测常数 $w \in \mathbb{R}$。
    1. 对平方误差和 $L_2(w) = \sum_{i=1}^n (w - y_i)^2$ 关于 $w$ 求导并令导数为零，证明唯一极小值点是样本*均值* $w^* = \frac{1}{n}\sum_{i=1}^n y_i$。
    1. 现在考虑绝对误差和 $L_1(w) = \sum_{i=1}^n |w - y_i|$。证明在任意不等于任何标签 $y_i$ 的点 $w$ 处，导数 $L_1'(w)$ 等于严格小于 $w$ 的标签个数减去严格大于 $w$ 的标签个数。$L_1'(w)$ 在哪些 $w$ 取值处不存在？由此得出 $L_1(w)$ 在 $\{y_1, \ldots, y_n\}$ 的任意样本*中位数*处取得最小值。
    1. 对于四个标签 $\{1, 1, 0, 10\}$，计算 $L_2$ 极小值点（均值）与 $L_1$ 极小值点（中位数）。如果离群标签 $10$ 被污染为 $100$，这两个极小值点分别会如何变化？

<!--en:8d227e94-->
1. **欧几里得范数的梯度**。计算任意非零向量 $\mathbf{x} \neq \mathbf{0}$ 处未平方欧几里得范数 $f(\mathbf{x}) = \|\mathbf{x}\|_2 = \sqrt{\sum_{i=1}^n x_i^2}$ 的梯度 $\nabla_{\mathbf{x}} f(\mathbf{x})$，并验证在梯度存在的每一处都有 $\|\nabla_{\mathbf{x}} f(\mathbf{x})\|_2 = 1$。在原点 $\mathbf{x} = \mathbf{0}$ 处梯度会发生什么，为什么？

<!--en:5253e0cf-->
1. **梯度下降的步长稳定性**。考虑使用学习率为 $\eta > 0$ 的梯度下降更新 $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta \nabla f(\mathbf{x}_k)$ 最小化各向同性二次碗函数 $f(\mathbf{x}) = \|\mathbf{x}\|_2^2$。
    1. 从 $\mathbf{x}_0 = (1, 1)^\top$ 出发，分别计算三种学习率 $\eta = 0.1$、$\eta = 1.0$ 与 $\eta = 2.0$ 迭代一步后的 $\mathbf{x}_1$ 以及新目标函数值 $f(\mathbf{x}_1)$。
    1. 用 $\mathbf{x}_k$ 和 $\eta$ 写出 $\mathbf{x}_{k+1}$ 的闭式表达。学习率 $\eta > 0$ 在什么范围内，梯度下降步能保证从任意非零起点 $\mathbf{x}_k \neq \mathbf{0}$ 严格降低 $f(\mathbf{x})$？哪一个特殊的 $\eta$ 值能一步直达全局极小值 $\mathbf{x}^* = \mathbf{0}$？当 $\eta > 1$ 时会发生什么？
    1. 刻画使梯度下降步保持参数向量不变（$\mathbf{x}_{k+1} = \mathbf{x}_k$）的驻点 $\mathbf{x}$，分别针对 $f(\mathbf{x}) = \|\mathbf{x}\|_2^2$ 和一般可微目标函数 $f$ 作答。

<!--en:2aa487b4-->
1. [code] **中心差分与前向差分对比**。● 本节分析的单侧*前向差分* $\frac{f(x+h) - f(x)}{h}$ 具有 $O(h)$ 的截断误差。对称的*中心差分*

   $$\frac{f(x+h) - f(x-h)}{2h}$$

   在 $x+h$ 与 $x-h$ 两处对 $f$ 求值，使 $O(h)$ 的二次项相互抵消。编写中心差分版本的 `quotient_error`，并在 `float64` 下沿对数步长网格 $h$ 对其求值：
    1. 对于二次损失 $L(w) = 3w^2 - 4w + 2$ 在 $w = 1$ 处，在同一双对数坐标轴上绘制前向差分与中心差分的误差曲线。解释为何在二次函数上，即便步长高达 $h = 10^{-1}$，中心差分误差也能直降到机器精度（$\sim 10^{-16}$）？
    1. 现在在非二次函数 $f(x) = e^x$ 于 $x = 0$ 处（$f'(0) = 1$）重复上述对比。比较中心差分曲线大 $h$ 截断分支的斜率与前向差分斜率为 $1$ 的分支，找出两种方法各自的最优步长 $h^*$ 与最小可达误差，并利用泰勒展开 $e^{\pm h} = 1 \pm h + \frac{h^2}{2} \pm \frac{h^3}{6} + \cdots$ 给出解释。

<!--en:d457ddb3-->
1. [code] **`float64` 与 `float32` 下的梯度检验**。● 虽然有限差分用于训练实在太慢，但中心有限差分是对人工推导或自定义内核梯度进行单元测试的黄金标准。
    1. 编写函数 `central_gradient(f, x, h=1e-5)`，通过中心差分估计 $f: \mathbb{R}^n \to \mathbb{R}$ 的梯度 $\nabla f(\mathbf{x})$。在 `float64` 下用它检验随机*非对称* $5 \times 5$ 矩阵 $\mathbf{A}$ 在随机向量 $\mathbf{x} \in \mathbb{R}^5$ 处的二次型梯度恒等式 $\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$，并报告五个坐标上的最大相对误差。
    1. 现在改用*错误*公式 $2\mathbf{A}\mathbf{x}$（忘记 $\mathbf{A}$ 非对称时的常见错误）运行同一校验。此时的相对误差有多大？
    1. 最后，使用框架张量在 32 位 `float32` 下、遍历 $h \in \{10^{-1}, 10^{-2}, \ldots, 10^{-6}\}$ 重复检验正确公式 $(\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$。哪个 $h$ 在 `float32` 下取得最小相对误差？为何它不同于前向差分的最优步长 $h^* \approx 10^{-4}$？在 `float32` 下应选用多大的相对误差阈值来清晰区分正确的梯度实现与错误实现？

<!--en:f162ccbe-->
[讨论](https://d2l.discourse.group/t/32)

<!--en:c02ea5db-->
[讨论](https://d2l.discourse.group/t/33)

<!--en:6e9d2b15-->
[讨论](https://d2l.discourse.group/t/197)

<!--en:1575f8ea-->
[讨论](https://d2l.discourse.group/t/17969)

<!--en:0cc0fd39-->
微分学：导数、梯度、雅可比矩阵与链式法则<br>**局部线性近似 · 切线斜率 · 最速下降 · 计算有向无环图 · 有限差分极限**

<!--en:9b0361c4-->
::: {.slide title="为何微积分驱动学习：优化的指南针"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:b0b2ea51-->
- **平滑代理替代平坦的 0–1 准确率**：阶跃误差几乎处处斜率为零；平滑损失（交叉熵、MSE）则提供局部切线 $f(x+h) \approx f(x) + f'(x)h$。

<!--en:7233b752-->
- **一次梯度对比 $d+1$ 次盲目试探**：逐一扰动 $d = 10^9$ 个权重需要 $10^9$ 次前向传播，而 $\nabla_{\mathbf{w}}\mathcal{L}$ 一次反向传播即可给出全部 $d$ 个坐标的上坡方向。

<!--en:83777c05-->
::: {.slide title="从割线斜率到导数"}

<!--en:bd012d73-->
[一元微积分]{.kicker}

<!--en:fbf2101b-->
- **导数** $f'(x)$ 是瞬时变化率——即 $(x, f(x))$ 与 $(x+h, f(x+h))$ 间**割线斜率**在 $h \to 0$ 时的极限：
  $$f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$$

<!--en:fd6e97a0-->
- 对 $L(w) = 3w^2 - 4w + 2$ 在 $w = 1$ 处展开 $L(1+h) = 1 + 2h + 3h^2$，得 $\frac{L(1+h)-L(1)}{h} = 2 + 3h \to 2$：

<!--en:2de1039e-->
::: {.slide title="将切线可视化为局部线性近似"}

<!--en:2e4fe053-->
[局部线性性]{.kicker}

<!--en:9b1d2771-->
- **在 $a$ 处的一阶泰勒展开**：
  $$f(x) \approx f(a) + f'(a)(x - a)$$
  在 $w = 1$（$L(1) = 1$、$L'(1) = 2$）处，切线为 $T(w) = 1 + 2(w - 1) = 2w - 1$。

<!--en:53adeff8-->
- **为何局部线性性为梯度下降提供依据**：取学习率 $\eta > 0$ 的小步长 $\Delta w = -\eta L'(w)$：
  $$L\big(w - \eta L'(w)\big) \approx L(w) - \eta \big[L'(w)\big]^2 < L(w)$$

<!--en:c87398d1-->
- 从 $w = 1$ 以 $\eta = 0.1$ 迈出一步得 $w = 1 - 0.1(2) = 0.8$，使 $L$ 从 $1.0$ 降至 $0.72$（切线预测为 $0.60$）。令 $L'(w^*) = 6w^* - 4 = 0$ 即得全局极小值 $w^* = 2/3$。

<!--en:d422adfc-->
::: {.slide title="基本微分法则与乘积法则"}

<!--en:8761149c-->
[解析微分]{.kicker}

<!--en:65cfcb23-->
| 函数 | 导数 $\frac{d}{dx}$ | 法则 | 公式 |

<!--en:3ae81821-->
| 常数 $C$ | $0$ | **线性性** | $(\alpha u + \beta v)' = \alpha u' + \beta v'$ |

<!--en:48112488-->
| 幂函数 $x^n$ | $n x^{n-1}$ | **乘积法则** | $(u\,v)' = u'v + u\,v'$ |

<!--en:3def97e7-->
| 指数 $e^x$ | $e^x$ | **商法则** | $(u/v)' = (u'v - u\,v')/v^2$ |

<!--en:df4c84c5-->
| 对数 $\ln x$ | $1/x$ | **$3w^2 - 4w + 2$** | $3(2w) - 4(1) = 6w - 4$ |

<!--en:f94a93c3-->
- **乘积法则的几何解释**：将矩形 $f(x)g(x)$ 增大 $h$，会增加两个细长条 $g(x)f'(x)h + f(x)g'(x)h$ 以及一个在 $h \to 0$ 时消失的 $O(h^2)$ 角块。

<!--en:ef667715-->
::: {.slide title="偏导数：切开多元曲面"}

<!--en:a36b8745-->
[多元微积分]{.kicker}

<!--en:f0c122a0-->
- 对于 $f: \mathbb{R}^n \to \mathbb{R}$，**偏导数** $\frac{\partial f}{\partial x_i}$ 固定除 $x_i$ 外的所有坐标，衡量一维切片的斜率：
  $$\frac{\partial f}{\partial x_i} = \lim_{h \to 0} \frac{f(x_1, \ldots, x_i + h, \ldots, x_n) - f(x_1, \ldots, x_n)}{h}$$

<!--en:9747374f-->
- 对直线损失 $L(w_1, w_2) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ 在 $\mathbf{w} = (1, 0)$ 处切片，得 $L(w_1, 0) = 3w_1^2 - 4w_1 + 2$ 与 $L(1, w_2) = 5w_2^2 + 4w_2 + 1$，因此 $\frac{\partial L}{\partial w_1} = 2$、$\frac{\partial L}{\partial w_2} = 4$：

<!--en:4ea1b61f-->
::: {.slide title="梯度向量：最速上升、最速下降与等值线"}

<!--en:3353e0e3-->
[梯度几何]{.kicker}

<!--en:74437d8b-->
- 将全部 $n$ 个偏导数堆叠成**梯度** $\nabla_{\mathbf{x}} f(\mathbf{x}) = \big[\frac{\partial f}{\partial x_1}, \ldots, \frac{\partial f}{\partial x_n}\big]^\top \in \mathbb{R}^n$。

<!--en:0f24fd93-->
- 由柯西–施瓦茨不等式，沿与 $\nabla f(\mathbf{x})$ 夹角为 $\theta$ 的单位向量 $\mathbf{u}$ 的方向变化率为 $D_{\mathbf{u}} f(\mathbf{x}) = \nabla f(\mathbf{x})^\top \mathbf{u} = \|\nabla f(\mathbf{x})\|_2 \cos\theta$：
  - **最速上升（$\theta = 0^\circ$）**：$\nabla f(\mathbf{x})$ 直指上坡方向。
  - **最速下降（$\theta = 180^\circ$）**：$-\nabla f(\mathbf{x})$ 直指下坡方向。
  - **垂直于等值线（$\theta = 90^\circ$）**：沿等值线 $f(\mathbf{x}) = c$ 有 $D_{\mathbf{u}} f = 0$。

<!--en:17539517-->
::: {.slide title="多元线性近似与梯度下降步"}

<!--en:106df48d-->
[一阶优化]{.kicker}

<!--en:8cf03165-->
同时对全部 $n$ 个坐标施加扰动 $\boldsymbol{\epsilon} \in \mathbb{R}^n$，会将各轴上的线性变化累加起来：

<!--en:8a82567b-->
- **保证局部下降**：取小学习率 $\eta > 0$ 的梯度下降步 $\boldsymbol{\epsilon} = -\eta \nabla_{\mathbf{x}} f(\mathbf{x})$，可得：
  $$f\big(\mathbf{x} - \eta \nabla_{\mathbf{x}} f(\mathbf{x})\big) \approx f(\mathbf{x}) - \eta \big\|\nabla_{\mathbf{x}} f(\mathbf{x})\big\|_2^2 \le f(\mathbf{x})$$

<!--en:2421b398-->
- 只要 $\nabla_{\mathbf{x}} f(\mathbf{x}) \neq \mathbf{0}$ 且 $\eta$ 小到使线性近似成立，每一步都会严格降低 $f$。

<!--en:623ff18a-->
- **为何梯度下降呈之字形振荡**：在直线模型 $\mathbf{w}_0 = [1, 0]^\top$ 处，$\nabla L(\mathbf{w}_0) = [2, 4]^\top$。取 $\eta = 0.1$ 更新一步：
  $$\mathbf{w}_1 = \begin{bmatrix} 1 \\ 0 \end{bmatrix} - 0.1 \begin{bmatrix} 2 \\ 4 \end{bmatrix} = \begin{bmatrix} 0.8 \\ -0.4 \end{bmatrix}, \quad L(\mathbf{w}_1) = 0.40 < 1.0$$

<!--en:37669c17-->
- 由于 $-\nabla L$ 垂直于*椭圆*等值线而非指向中心 $\mathbf{w}^* = [7/6, -1/2]^\top$，轨迹沿山谷呈之字形下降。

<!--en:a3bdabb4-->
::: {.slide title="多元链式法则与计算有向无环图"}

<!--en:f5f26c40-->
[复合函数与 DAG]{.kicker}

<!--en:073f9d6b-->
- **单路径链式法则**：当 $z = f(u)$ 且 $u = g(x)$ 时，局部灵敏度沿边序列 $x \to u \to z$ 相乘：
  $$\frac{dz}{dx} = \frac{dz}{du}\frac{du}{dx}$$

<!--en:c1ea5a0b-->
- **DAG 上的多元链式法则**：当 $y = f(\mathbf{u})$ 依赖中间节点 $u_1, \ldots, u_m$，且每个 $u_i = g_i(\mathbf{x})$ 依赖输入 $x_1, \ldots, x_n$ 时：
  $$\frac{\partial y}{\partial x_j} = \sum_{i=1}^m \frac{\partial y}{\partial u_i} \frac{\partial u_i}{\partial x_j} \quad \Longleftrightarrow \quad \nabla_{\mathbf{x}} y = \mathbf{J}^\top \nabla_{\mathbf{u}} y$$

<!--en:3f877869-->
- **图法则**：沿从 $x_j$ 到 $y$ 的每条有向路径将边权（局部导数）相乘，再**对所有并行路径求和**。

<!--en:ef967a43-->
::: {.slide title="实例演示：在计算 DAG 上对并行路径求和"}

<!--en:554e0ed7-->
[多元链式法则实战]{.kicker}

<!--en:f5ceab83-->
对于 $z = u^2 + v$（其中 $u = x_1 x_2$、$v = x_2^2$）在 $(x_1, x_2) = (1, 2)$ 处：

<!--en:701e3104-->
- **前向（蓝色）**：$u = 2,\; v = 4 \implies z = 2^2 + 4 = 8$。

<!--en:0f568de6-->
- **反向（红色）**：上游伴随量为 $\frac{\partial z}{\partial u} = 2u = 4$ 与 $\frac{\partial z}{\partial v} = 1$：
  $$\frac{\partial z}{\partial x_1} = 4 \cdot 2 = 8, \quad \frac{\partial z}{\partial x_2} = 4(1) + 1(4) = 8$$

<!--en:6098f9b6-->
- 复用 $\frac{\partial z}{\partial u} = 4$ 避免了将 $z(x_1, x_2)$ 做符号展开。

<!--en:710b680e-->
::: {.slide title="矩阵微积分恒等式与向量值雅可比矩阵"}

<!--en:08e5232d-->
[向量与矩阵微积分]{.kicker}

<!--en:ed87852b-->
| 表达式 | 函数 $f(\mathbf{x})$ | 梯度 / 雅可比矩阵 | 在深度学习中的应用 |

<!--en:f7baacb3-->
| **线性形式** | $\mathbf{a}^\top \mathbf{x}$ | $\nabla_{\mathbf{x}}(\mathbf{a}^\top \mathbf{x}) = \mathbf{a}$ | 线性神经元 $\mathbf{w}^\top \mathbf{x} + b$ |

<!--en:0569b947-->
| **二次型** | $\mathbf{x}^\top \mathbf{A} \mathbf{x}$ | $\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ | 海森矩阵项（$\mathbf{A} = \mathbf{A}^\top$ 时为 $2\mathbf{A}\mathbf{x}$） |

<!--en:1cd38ae2-->
| **平方 $L_2$ 范数** | $\|\mathbf{x}\|_2^2 = \mathbf{x}^\top \mathbf{x}$ | $\nabla_{\mathbf{x}}\|\mathbf{x}\|_2^2 = 2\mathbf{x}$ | 权重衰减与 MSE 残差 |

<!--en:ad10c17c-->
| **最小二乘** | $\|\mathbf{X}\mathbf{w} - \mathbf{y}\|_2^2$ | $\nabla_{\mathbf{w}} L = 2\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y})$ | 线性回归批量梯度 |

<!--en:441ef7f1-->
| **向量映射** | $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$ | $\mathbf{J}_{\mathbf{f}}(\mathbf{x}) \in \mathbb{R}^{m \times n},\; (\mathbf{J}_{\mathbf{f}})_{ij} = \frac{\partial f_i}{\partial x_j}$ | 串联网络层：$\mathbf{J}_{\mathbf{f} \circ \mathbf{g}} = \mathbf{J}_{\mathbf{f}}\mathbf{J}_{\mathbf{g}}$ |

<!--en:4c9b0701-->
对于任意仿射映射 $\mathbf{u} = \mathbf{A}\mathbf{x} + \mathbf{b}$，有 $\mathbf{J}_{\mathbf{u}}(\mathbf{x}) = \mathbf{A}$，因此反向传播 $\nabla_{\mathbf{u}} y$ 只需左乘 $\mathbf{A}^\top$：$\nabla_{\mathbf{x}} y = \mathbf{A}^\top \nabla_{\mathbf{u}} y$。

<!--en:dc5877d2-->
::: {.slide title="从链式法则到反向传播：向量雅可比积"}

<!--en:37c3ee3d-->
[前向与反向传播]{.kicker}

<!--en:abcf1fe8-->
- **两阶段计算图（$\mathbf{w} \to \mathbf{r} \to L$）**：前向传播计算 $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$ 与 $L = \|\mathbf{r}\|_2^2$。

<!--en:2c7c60c4-->
- **反向 VJP**：以 $O(mn)$ FLOPs 将 $\nabla_{\mathbf{r}} L = 2\mathbf{r}$ 反向传播为 $\nabla_{\mathbf{w}} L = \mathbf{X}^\top (2\mathbf{r})$：

<!--en:67634904-->
::: {.slide title="为何不直接使用数值有限差分？"}

<!--en:01e101ba-->
[数值微分与解析微分]{.kicker}

<!--en:2a67ea66-->
用 $f'(x) \approx \frac{f(x+h) - f(x)}{h}$ 近似导数在深度学习中有**两大致命缺陷**：

<!--en:45c0f3f8-->
1. **数值误差 V 形曲线**：
   - **$h$ 过大**：泰勒截断误差按 $O(h)$（中心差分为 $O(h^2)$）增长。
   - **$h$ 过小**：相近浮点数相减 $f(x+h) - f(x)$ 抹去尾数位（**灾难性相消**，误差 $\sim \epsilon / h$，使 `float32` 最多保留 $\sim 4$ 位有效数字）。

<!--en:b6cf0bff-->
2. **$O(d)$ 计算爆炸**：逐一扰动 $d = 10^9$ 个权重每步需要 **$10^9 + 1$ 次前向传播**，而反向模式自动微分（§{sec_autograd}）只需**一次反向传播**。

<!--en:8e717126-->
::: {.slide title="概念检验：梯度、等值线与链式法则"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:fc0740c9-->
1. **梯度几何**：在 $\mathbf{x} = (1, 2)$ 处，$\nabla f(\mathbf{x}) = [3, -4]^\top$。**最速下降**的单位向量 $\mathbf{u}^*$、方向变化率 $D_{\mathbf{u}^*} f(\mathbf{x})$ 以及与等值线相切的向量分别是什么？

<!--en:db4a526f-->
2. **矩阵微积分陷阱**：对于非对称矩阵 $\mathbf{A} = [[1, 2], [0, 1]]$ 和 $\mathbf{x} = [1, 1]^\top$，$\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x})$ 等于什么？为何 $2\mathbf{A}\mathbf{x}$ 是错的？

<!--en:f068524e-->
3. **扩展到深度网络**：对于 $d = 10^8$ 个参数，中心差分与反向传播每步分别需要多少次前向传播？

<!--en:557b98b6-->
**答案**：

<!--en:13e7aad7-->
1. $\|\nabla f\|_2 = 5 \implies \mathbf{u}^* = \mathbf{[-3/5,\, 4/5]^\top}$，变化率为 $-\|\nabla f\|_2 = \mathbf{-5}$。切向量为 $\mathbf{[4, 3]^\top}$（$3(4) - 4(3) = 0$）。

<!--en:c9c83500-->
2. $\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x} = \mathbf{[4, 4]^\top}$（由于 $\mathbf{A} \neq \mathbf{A}^\top$，$2\mathbf{A}\mathbf{x} = [6, 2]^\top$ 遗漏了转置后的乘积法则项）。

<!--en:06c13fb1-->
3. 中心差分需要 **$2d = 2 \times 10^8$ 次前向传播**；反向传播只需 **1 次前向 + 1 次反向传播**（$\approx 2\text{--}3\times$ 单次前向传播）。

<!--en:0ce49791-->
::: {.slide title="小结：微积分对象、形状、几何意义与优化作用"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:4db68606-->
| 微积分对象 | 公式 | 形状 | 几何意义 | 在深度学习中的作用 |

<!--en:3d998d7e-->
| **导数** $f'(x)$ | $\lim_{h \to 0} \frac{f(x+h)-f(x)}{h}$ | `()` | $x$ 处切线斜率 | 一维线性近似 $f(x+h) \approx f(x) + f'(x)h$ |

<!--en:66674809-->
| **偏导数** $\frac{\partial f}{\partial x_i}$ | 固定 $x_{j \neq i}$ 时的导数 | `()` | 沿轴 $i$ 切片的斜率 | 损失对单个权重 $w_i$ 的灵敏度 |

<!--en:4d8c76bd-->
| **梯度** $\nabla_{\mathbf{x}} f(\mathbf{x})$ | $[\partial f/\partial x_1, \ldots, \partial f/\partial x_n]^\top$ | **`(n,)`** | 指向上坡且 $\perp$ 等值线 | 下降步 $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla_{\mathbf{w}}\mathcal{L}$ |

<!--en:2d9a0cbf-->
| **雅可比矩阵** $\mathbf{J}_{\mathbf{f}}(\mathbf{x})$ | $(\mathbf{J}_{\mathbf{f}})_{ij} = \partial f_i / \partial x_j$ | **`(m, n)`** | 局部线性映射 $\mathbf{J}\mathbf{h}$ | 层与层之间的灵敏度矩阵 |

<!--en:8b4f33b9-->
| **链式法则（VJP）** | $\nabla_{\mathbf{x}} y = \mathbf{J}_{\mathbf{u}}(\mathbf{x})^\top \nabla_{\mathbf{u}} y$ | `(n,)` | 对所有 DAG 路径求和 | 反向模式反向传播（§{sec_autograd}） |

<!--en:bde749dc-->
| **有限差分** | $\frac{f(x+h)-f(x-h)}{2h}$ | $2d$ 次求值 | $[x-h, x+h]$ 上的割线斜率 | `float64` 单元测试梯度检验 |
