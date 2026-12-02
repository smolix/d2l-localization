<!--en:2867bcfd-->
# 约束优化

<!--en:0e94fa30-->
到此为止，我们优化的每个参数都可以自由取任意实数值，因此寻找最小值就意味着搜寻梯度为零的点。但深度学习中的许多量并不享有这种自由：注意力权重必须非负且和为一，梯度裁剪将更新量的范数封顶在给定阈值，范数预算限制了权重向量的大小，支持向量机则要求每个训练样本的间隔至少为一。当变量必须留在可行集内部时，最优解处的梯度很少为零，前几节的零梯度检验随之失效。在约束条件下，我们该如何识别最优点，又该如何计算它？

<!--en:40c9fac7-->
梯度裁剪提供了最简单的具体例子。假设要把向量 $\mathbf{y} = (3, 4)$ 裁剪到范数不超过 $1$。将其缩放为单位长度得到 $(0.6, 0.8)$，这正是单位圆盘上离 $\mathbf{y}$ 最近的点。换言之，$(0.6, 0.8)$ 在圆盘 $\|\mathbf{x}\| \le 1$ 上最小化距离平方 $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$，取得最优值 $f = 8$。然而该处的梯度是 $(-2.4, -3.2)$，远非零向量。$(0.6, 0.8)$ 之所以最优，是因为不存在任何*允许*的方向能降低 $f$：任何保持 $\|\mathbf{x}\| \le 1$ 的移动在一阶意义上要么增大 $f$，要么使其保持不变。要处理这类问题，我们既需要替代零梯度条件的新判据，也需要替代普通梯度下降的新算法——因为普通梯度下降会径直走出可行集。

<!--en:e2aca00f-->
替代“梯度为零”的做法是为每条约束引入一个标量，称为它的*乘子*，用来衡量最优点顶在约束边界上的力度。在 $(0.6, 0.8)$ 处，边界沿外法线方向以强度 $4$ 反推回来，于是 $(-2.4, -3.2) + 4\,(0.6, 0.8) = \mathbf{0}$。乘子给出了一阶最优性条件：等式约束对应拉格朗日条件，不等式约束对应 Karush–Kuhn–Tucker（KKT）条件。与此同时，把 $(3, 4)$ 映到 $(0.6, 0.8)$ 的投影启发了一个直截了当的算法：先走一步普通梯度下降，再投影回最近的可行点。而当硬边界被替换为带尖角的惩罚项（例如lasso施加在每个权重上的绝对值惩罚）时，投影推广为*近端步*，能把小权重直接压成精确的零。贯穿本节，凸性（:numref:`sec_mdl-convexity`）将把这些条件升级为全局最优保证，并确保算法收敛。

<!--en:c13c2743-->
三条核心思想支撑全节：KKT 条件及其在凸问题下的充分性、刻画投影的钝角不等式，以及软阈值化。

<!--en:44420906-->
## 等式约束与拉格朗日乘子

<!--en:4d911d1c-->
### 相切性与拉格朗日条件

<!--en:22daf9e8-->
等式约束比不等式约束更简单，因此先将裁剪示例中的实心圆盘换成它的边界：在单位圆周 $h(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) = 0$ 上最小化 $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$（$\mathbf{y} = (3, 4)$）。更一般地，我们要在单条等式约束下最小化可微目标 $f : \mathbb{R}^n \to \mathbb{R}$：

<!--en:e4132a97-->
由于可行集是一张曲面（二维中是一条曲线）而非全维区域，每次可行移动都必须留在该曲面上。

<!--en:2cdfffbb-->
:numref:`fig_mdl-opt-lagrange-tangency` 展示了最优点的几何特征。假设我们站在可行点处，且 $f$ 的等值线*穿过*圆周，那么 $\nabla f$ 沿圆周方向存在非零分量，沿着该分量的反方向在圆周上滑动即可在不离开可行集的前提下降低 $f$，因此该点绝不可能是最优点。最优点只能出现在等值线与圆周*相切*的位置，此时沿圆周的任意微小移动在一阶意义上都不改变 $f$。既然相切曲线共享平行的法向量，最优点处 $\nabla f$ 必为 $\nabla h$ 的标量倍。

<!--en:c119099e-->
![在单位圆周 $h(\mathbf{x})=0$ 上最小化 $f=\tfrac12\|\mathbf{x}-\mathbf{y}\|^2$（$\mathbf{y}=(3,4)$）。等值线穿过圆周处，$\nabla f$ 沿约束有非零分量，提供可行下降方向。在 $\mathbf{x}^\star=(0.6,0.8)$ 处等值线与圆周相切且 $\nabla f=-4\,\nabla h$。对径点 $(-0.6,-0.8)$ 同样满足相切条件（$\nu=-6$），但它是最大值点。](../img/mdl-opt-lagrange-tangency.svg)

<!--en:00542f2e-->
**命题（拉格朗日条件）**。*设 $\mathbf{x}^\star$ 是 $f$ 在 $\{\mathbf{x} : h(\mathbf{x}) = 0\}$ 上的局部最小值点。假定 $f$ 在 $\mathbf{x}^\star$ 处可微，$h$ 在 $\mathbf{x}^\star$ 附近连续可微且 $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$。则存在唯一标量 $\nu^\star$（称为**拉格朗日乘子**）使得*

<!--en:a8e53cd0-->
换言之，目标函数的梯度与约束法向量的某个倍数相平衡。这与 :numref:`subsec_mdl-lagrange` 中证明的拉格朗日条件完全一致，那里将约束写作 $g(\mathbf{x}) = c$、条件写作 $\nabla f = \mu\,\nabla g$。令 $h = g - c$、$\nu = -\mu$ 即可统一两种形式；这里采用加号是为了与下文引入的拉格朗日函数符号一致。

<!--en:8c81616a-->
检验 :numref:`fig_mdl-opt-lagrange-tangency` 中的切点 $(0.6, 0.8)$：$\nabla f = \mathbf{x} - \mathbf{y} = (-2.4, -3.2)$，$\nabla h = \mathbf{x} = (0.6, 0.8)$。两向量确实平行，且 $\nabla f = -4\,\nabla h$，给出 $\nu^\star = 4$。

<!--en:45f64196-->
假设 $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$ 是我们遇到的第一个**约束规范**，它绝非细枝末节，而是不可或缺的。考虑在 $h(\mathbf{x}) = x_1^2 + x_2^2 = 0$ 下最小化 $f(\mathbf{x}) = x_1$。可行集仅含单点 $\mathbf{0}$，它自动是最小值点；但 $\nabla f(\mathbf{0}) = (1, 0)$ 而 $\nabla h(\mathbf{0}) = \mathbf{0}$，不存在任何乘子 $\nu^\star$ 满足 :eqref:`eq_mdl-opt-lagrange-condition`。因为可行集塌缩为毫无切方向的单点，相切论证无从着力。

<!--en:9cb507a0-->
### 拉格朗日函数

<!--en:075d0b3e-->
注意我们有两个未知量 $\mathbf{x}$ 与 $\nu$，以及两项要求：梯度平行与可行性。两项要求可以打包进关于 $(\mathbf{x}, \nu)$ 的单个函数的驻点条件，称为**拉格朗日函数**，它将乘子加权的约束加到目标函数上：

<!--en:d2e34577-->
令 $\mathcal{L}$ 的所有偏导数为零，得

<!--en:0e95aa19-->
同时恢复了 :eqref:`eq_mdl-opt-lagrange-condition` 与等式约束。如此一来，关于 $\mathbf{x}$ 的约束优化问题就转化成了关于 $(\mathbf{x}, \nu)$ 的无约束驻点问题。

<!--en:150fe69f-->
我们用拉格朗日函数求解单位圆周问题。关于 $\mathbf{x}$ 的驻点条件给出 $\nabla_{\mathbf{x}}\mathcal{L} = (\mathbf{x} - \mathbf{y}) + \nu\mathbf{x} = \mathbf{0}$，因此 $\mathbf{x} = \mathbf{y}/(1 + \nu)$ 必位于过原点与 $\mathbf{y}$ 的直线上。施加可行性 $\|\mathbf{x}\| = 1$ 要求 $|1 + \nu| = \|\mathbf{y}\| = 5$，解出两组解：

<!--en:ee3fa255-->
* $\nu = 4$：$\mathbf{x} = (0.6, 0.8)$，距 $\mathbf{y}$ 为 $4$，$f = 8$；

<!--en:8446d07f-->
* $\nu = -6$：$\mathbf{x} = (-0.6, -0.8)$，距 $\mathbf{y}$ 为 $6$，$f = 18$。

<!--en:d9631d07-->
第二个解是圆周上离 $\mathbf{y}$ *最远*的点。这凸显了一个重要警示：拉格朗日条件是必要条件而非充分条件，因为它在曲面上 $f$ 的每一个驻点（包括最大值和鞍点）都成立。此处乘子的符号区分了最小值与最大值；下一节转向不等式约束时，KKT 条件会将这一符号规则推广为一般法则。

<!--en:6b4aea98-->
当存在多条等式约束 $h_j(\mathbf{x}) = 0$（$j = 1, \ldots, p$）时，每条约束各配一个乘子，拉格朗日函数写作 $\mathcal{L} = f + \sum_j \nu_j h_j$。只要约束梯度 $\nabla h_j(\mathbf{x}^\star)$ 线性无关，同样的推理表明 $\nabla f(\mathbf{x}^\star)$ 落在约束法向量的*张成空间*内——即目标梯度由约束梯度的线性组合相平衡。

<!--en:290942e6-->
### 超平面上离原点最近的点

<!--en:a7816eb9-->
最简单的线性约束问题是求超平面上离原点最近的点：在 $h(\mathbf{x}) = \mathbf{a}^\top\mathbf{x} - b = 0$ 下最小化 $f(\mathbf{x}) = \tfrac12\|\mathbf{x}\|^2$。令 $\mathcal{L} = \tfrac12\|\mathbf{x}\|^2 + \nu(\mathbf{a}^\top\mathbf{x} - b)$ 的梯度为零得 $\mathbf{x} + \nu\mathbf{a} = \mathbf{0}$，因此最近点必沿法向量 $\mathbf{a}$ 方向。将 $\mathbf{x} = -\nu\mathbf{a}$ 代入约束得 $-\nu\|\mathbf{a}\|^2 = b$，锁定 $\nu^\star = -b/\|\mathbf{a}\|^2$。解与最优值因此为

<!--en:904be79b-->
几何上看，最近点位于沿单位法向量 $\mathbf{a}/\|\mathbf{a}\|$ 距离 $b/\|\mathbf{a}\|$ 处，与 :numref:`sec_mdl-geometry-linear-algebraic-ops` 的投影公式一致。

<!--en:d86f540d-->
取 $\mathbf{a} = (3, 4)$、$b = 5$，我们再次落到 $(0.6, 0.8)$，此时 $\nu^\star = -0.2$、$p^\star = \tfrac12$：直线 $3x_1 + 4x_2 = 5$ 恰好在 $(0.6, 0.8)$ 处与单位圆相切。注意乘子远不止是代数工具：若将 $b$ 从 $5$ 轻推至 $5.1$（把直线推离原点一点），最优值上升约 $0.02 = -\nu^\star \cdot 0.1$。正如 :numref:`subsec_mdl-shadow-prices` 将在一般情形下证明的那样，这正是乘子恒常度量的含义：最优值对约束平移的灵敏度。

<!--en:845d66e9-->
## 不等式约束与 KKT 条件

<!--en:6d439bac-->
### 活跃约束与非活跃约束

<!--en:a58f414a-->
机器学习中的大多数约束都是单侧的：范数至多为 $r$、概率至少为 $0$，或不超过资源预算。我们将不等式约束写成标准形式

<!--en:a2168a9b-->
使得每个 $g_i$ 在其可行区域严格内部为负、沿边界为零。在解 $\mathbf{x}^\star$ 处，每条不等式都处于两种状态之一。如果 $g_i(\mathbf{x}^\star) < 0$，该约束是**非活跃的**（inactive）：解位于区域严格内部，因此该约束在局部不起作用。如果 $g_i(\mathbf{x}^\star) = 0$，该约束是**活跃的**（active）：解恰好落在边界上，此时不等式的作用如同等式。

<!--en:a34f5462-->
梯度裁剪清晰地展示了这两种状态。假设我们将向量 $\mathbf{y}$ 投影到半径为 $r$ 的欧氏球上，即最小化 $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$，受约束于 $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - r^2) \le 0$。引入乘子 $\lambda$ 后，$f + \lambda g$ 的平稳性给出 $(\mathbf{x} - \mathbf{y}) + \lambda\mathbf{x} = \mathbf{0}$，因此 $\mathbf{x} = \mathbf{y}/(1 + \lambda)$ 始终是 $\mathbf{y}$ 的径向缩放。处于哪种状态取决于 $\|\mathbf{y}\|$：

<!--en:9c6e1853-->
* 如果 $\|\mathbf{y}\| \le r$，那么 $\mathbf{y}$ 本身已经可行并直接最小化 $f$。约束非活跃，$\lambda^\star = 0$，且 $\mathbf{x}^\star = \mathbf{y}$；例如，当 $r = 1$ 时，$\mathbf{y} = (0.3, 0.4)$ 保持不变。

<!--en:4e5d4527-->
* 如果 $\|\mathbf{y}\| > r$，任何内点都不可能最优，因为任何内部极小值都必须是 $f$ 的无约束极小值，而唯一的无约束极小值位于不可行点 $\mathbf{y}$。因此约束必然活跃，且 $\|\mathbf{x}^\star\| = r$ 迫使 $\lambda^\star = \|\mathbf{y}\|/r - 1 > 0$。对于 $\mathbf{y} = (3, 4)$ 和 $r = 1$，我们得到 $\lambda^\star = 4$、$\mathbf{x}^\star = (0.6, 0.8)$ 以及 $p^\star = \tfrac12 \cdot 4^2 = 8$。

<!--en:85e5d559-->
两种情形可以合并为单一公式：

<!--en:7b0983c6-->
它保持短向量不变，并将长向量缩放到范数 $r$。将其应用于梯度向量，便是*梯度裁剪* :cite:`Pascanu.Mikolov.Bengio.2013`。在代码中，这种分情况讨论化为一个 `max`，我们可以直接验证：在裁剪后的点处，$f$ 的梯度恰好被 $\lambda^\star$ 倍的约束梯度 $\nabla g(\mathbf{x}) = \mathbf{x}$ 所抵消。

<!--en:84fda57e-->
尽管 $\nabla f$ 远非零，平稳性依然成立：目标梯度 $(-2.4, -3.2)$ 与边界的推力 $(2.4, 3.2)$ 之和为零，而乘子 $\lambda^\star = 4$ 恰好给出两者长度之比。

<!--en:c8995615-->
注意乘子符号的几何意义。由于离开球体时 $g(\mathbf{x})$ 增大，其梯度 $\nabla g = \mathbf{x}$ 指向外部。写作 $-\nabla f = \lambda\nabla g$ 且 $\lambda > 0$ 的平稳性表明：下降方向 $-\nabla f$ 向外拉动，而边界墙将其顶回。如果 $-\nabla f$ 转而指向内部，我们就可以步入球体内部以降低 $f$，因此该点不可能是最优的。负乘子因而被排除：$\lambda = -6$ 会选出圆周远端的点 $(-0.6, -0.8)$，那是圆盘上的极大值而非极小值。与等式约束不同，不等式边界墙只朝一个方向施力。

<!--en:1430fa5b-->
### Karush–Kuhn–Tucker 条件

<!--en:3d991241-->
将不等式约束与等式约束结合，得到一般优化问题

<!--en:cd35ba8a-->
其**拉格朗日函数**（Lagrangian）为每条约束分配一个乘子，并要求不等式乘子非负：

<!--en:06da237d-->
在任何满足约束规范（下一小节将具体说明）的局部极小值 $\mathbf{x}^\star$ 处，都存在满足以下四条 **Karush–Kuhn–Tucker（KKT）条件** :cite:`Karush.1939,Kuhn.Tucker.1951` 的乘子：

<!--en:abfae1b8-->
我们在前面的例子中已经见过前三条条件：梯度平衡、满足约束本身，以及不等式乘子的单向符号限制。第四条即**互补松弛性**（complementary slackness），它断言对每个 $i$，$\lambda_i^\star$ 和 $g_i(\mathbf{x}^\star)$ 中至少有一个为零。因此，每条非活跃约束（$g_i(\mathbf{x}^\star) < 0$）都会自动获得 $\lambda_i^\star = 0$，从而从平稳性方程中消失。需要留意其中的微妙不对称性：正乘子保证约束必定活跃，但活跃约束仍可能对应 $\lambda_i^\star = 0$——前提是它恰好擦过 $\mathbf{x}^\star$ 却不施加任何推力。在球投影例子中，互补松弛性精确编码了我们手动完成的分情况讨论，在 $(0.6, 0.8)$ 处有 $\lambda^\star g(\mathbf{x}^\star) = 4 \cdot 0 = 0$。

<!--en:bbd23a40-->
:numref:`fig_mdl-opt-kkt-active-set` 展示了平稳性与对偶可行性结合后的几何图像。在最优点处，下降方向 $-\nabla f$ 必须是各活跃约束外法向量的非负线性组合。等价地，$-\nabla f$ 位于这些外法向量张成的锥（即*法锥*）内部，而非活跃约束没有任何贡献。

<!--en:426e7ac3-->
![两条不等式约束定义的可行域上 KKT 条件的几何意义。在 (a) 中，$\mathbf{x}^\star$ 处一条约束活跃、另一条非活跃：$-\nabla f$ 与活跃外法向量同向且 $\lambda_1 > 0$，而 $\lambda_2 = 0$。在 (b) 中，两条约束在角点处同时活跃，因此 $-\nabla f$ 必须落在由两个外法向量张成的阴影法锥内。橙色弧线表示 $f$ 围绕其无约束极小值点 (+) 的等值线。](../img/mdl-opt-kkt-active-set.svg)

<!--en:98f28c69-->
与拉格朗日条件一样，KKT 条件是一阶条件，本身并不充分。考虑在 $[-1, 1]$ 上最小化 $f(x) = -x^2$，写作 $x - 1 \le 0$ 和 $-1 - x \le 0$。在 $x = 0$ 处梯度为零，两条约束均非活跃，将两个乘子都设为零即可满足全部四条 KKT 条件——然而 $x = 0$ 却是*极大值*。真正的极小值 $x = \pm 1$ 同样是 KKT 点，各自在活跃边界约束上的乘子均为 $2$。

<!--en:3ee3f851-->
### 约束规范与充分性

<!--en:7a5416b2-->
这留下两个互补的问题。第一，局部极小值在什么条件下*必然*满足 KKT 条件？第二，KKT 点在什么条件下*必然*是极小值？

<!--en:166c0f5e-->
对于第一个问题，答案与等式情形平行：只要约束规范成立，极小值就必然满足 KKT 条件。最常见的一般性条件是*线性无关约束规范*（LICQ）。设 $\mathbf{x}^\star$ 是 :eqref:`eq_mdl-opt-standard-problem` 的局部极小值，且 $f$、$g_i$ 和 $h_j$ 连续可微。若所有活跃不等式约束的梯度与所有等式约束的梯度构成的集合 $\{\nabla g_i(\mathbf{x}^\star) : g_i(\mathbf{x}^\star) = 0\} \cup \{\nabla h_j(\mathbf{x}^\star) : j = 1, \ldots, p\}$ 线性无关，则必然存在满足 :eqref:`eq_mdl-opt-kkt` 的乘子（:citet:`Nocedal.Wright.2006`，第 12 章）。LICQ 直接推广了 $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$，而练习 :exref:`ex_mdl-constrained-degenerate-constraints` 展示了它失效时会发生什么问题。

<!--en:98df1be5-->
对于凸问题，存在一种简单得多的检验方法，只需找到单个可行点，而不必在未知解处检查梯度。当 $f$ 和每个 $g_i$ 均为凸函数、每个 $h_j$ 均为仿射函数时，称问题 :eqref:`eq_mdl-opt-standard-problem` 为*凸问题*。如果存在一点 $\bar{\mathbf{x}}$ 满足以下条件，则该凸问题满足 **Slater 条件** :cite:`Slater.1950`：

<!--en:4aad0c89-->
通俗地说，$\bar{\mathbf{x}}$ 必须可行，并且严格位于每条弯曲不等式约束的内部；如果所有约束都是仿射的，那么只要存在可行点就已经满足 Slater 条件。（当 $f$ 或某些 $g_i$ 仅定义在 $\mathbb{R}^n$ 的子集上时——本书不会出现这种情形——$\bar{\mathbf{x}}$ 还必须位于该定义域的相对内部。）对于欧氏球，$\bar{\mathbf{x}} = \mathbf{0}$ 立即适用，因为 $g(\mathbf{0}) = -r^2/2 < 0$。只要具有可微 $f$ 和 $g_i$ 的凸问题满足 Slater 条件，每个极小值都是 KKT 点 :cite:`Boyd.Vandenberghe.2004`。更深层的原因是强对偶性，:numref:`subsec_mdl-strong-duality` 将从同一条件推导出这一结论。

<!--en:aa6929d5-->
凸性同样解决了第二个问题，给出本节最有用的单个结论。

<!--en:e34b34f1-->
**命题（凸性下的 KKT 充分性）**。*在问题 :eqref:`eq_mdl-opt-standard-problem` 中，设 $f$ 和每个 $g_i$ 均凸且可微，每个 $h_j$ 均仿射。若 $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 满足 KKT 条件 :eqref:`eq_mdl-opt-kkt`，则 $\mathbf{x}^\star$ 是全局极小值。*

<!--en:5342166d-->
**证明**。定义 $\varphi(\mathbf{x}) = \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$。由于 $\lambda_i^\star \ge 0$，$\varphi$ 是凸函数的非负线性组合加上仿射项，因此 $\varphi$ 是凸函数。平稳性表明 $\nabla\varphi(\mathbf{x}^\star) = \mathbf{0}$，这意味着 $\mathbf{x}^\star$ 是 $\varphi$ 在整个 $\mathbb{R}^n$ 上的*全局*极小值点。现在任取可行点 $\mathbf{x}$。由 $\lambda_i^\star \ge 0$、$g_i(\mathbf{x}) \le 0$ 以及 $h_j(\mathbf{x}) = 0$，我们有

<!--en:9c7ce807-->
其中最后一个等号由互补松弛性（$\sum_i \lambda_i^\star g_i(\mathbf{x}^\star) = 0$）和原始可行性（$h_j(\mathbf{x}^\star) = 0$）得出。$\blacksquare$

<!--en:5fe45b2c-->
注意这个简短证明中蕴含着一条更普遍的原理。对于*任意*固定的 $\boldsymbol{\lambda} \ge 0$，第一个不等式对所有可行 $\mathbf{x}$ 都成立，因此对 $\mathbf{x}$ 最小化拉格朗日函数总能给出约束最优值的一个下界；而在 KKT 乘子处，该下界是精确的。:numref:`sec_mdl-lagrangian-duality` 将由此建立完整的对偶理论。由此可见，对凸问题而言，KKT 条件始终充分——在 Slater 条件下也同样必要，从而完整刻画了全局极小值。

<!--en:1763ee2b-->
## 投影与投影梯度下降

<!--en:bf130831-->
KKT 条件告诉我们如何*识别*最优点，对于简单约束还能让我们手工求解。但要更普遍地*计算*最优解，我们将梯度下降与最近可行点运算结合起来：先走一步标准梯度步，一旦越出可行集，就立刻投影回去。

<!--en:84098937-->
### 凸集上的投影

<!--en:8c34800f-->
对于非空闭凸集 $C \subseteq \mathbb{R}^n$，点 $\mathbf{y}$ 在 $C$ 上的**投影**是 $C$ 中距离 $\mathbf{y}$ 唯一的最近点：

<!--en:a4eeda9a-->
为什么唯一极小值点总是存在？因为我们可以将 $C$ 与一个以 $\mathbf{y}$ 为中心的大闭球求交，而不会漏掉最优点；该交集既闭又有界（因而是紧集），所以连续目标函数必在其上取到最小值。平方距离的严格凸性进一步排除了并列情形，从而使 $\Pi_C$ 成为良定义的映射。

<!--en:78c5d641-->
我们已经算出了两个闭式投影：到超平面上的投影（最近点问题）以及到球体上的投影（裁剪公式）。到半空间 $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} \ge b\}$ 上的投影直接由超平面公式推出：如果 $\mathbf{y}$ 已经满足不等式，则保持不动；如果违反不等式，则沿 $\mathbf{a}$ 直线移回边界超平面：

<!--en:a472c276-->
闭凸集上的投影服从一条极其简洁的几何刻画。设 $\hat{\mathbf{x}} = \Pi_C(\mathbf{y})$ 是 $\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ 在 $C$ 上的极小值点。对任意其他点 $\mathbf{x} \in C$，凸性保证连接 $\hat{\mathbf{x}}$ 与 $\mathbf{x}$ 的整条线段都在 $C$ 内。因此，从 $\hat{\mathbf{x}}$ 朝 $\mathbf{x}$ 移动在一阶上不能降低目标函数，其方向导数必然非负：$(\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}}) \ge 0$。反转符号即得**钝角不等式**（亦称变分不等式）：

<!--en:d655ce84-->
从几何上看，*残差*向量 $\mathbf{y} - \Pi_C(\mathbf{y})$ 与从 $\Pi_C(\mathbf{y})$ 指向每个 $\mathbf{x} \in C$ 的向量之间夹角不小于 $90^\circ$（:numref:`fig_mdl-opt-projection-inequality` 的图 (a)）。换言之，过 $\Pi_C(\mathbf{y})$ 且以 $\mathbf{y} - \Pi_C(\mathbf{y})$ 为法向量的超平面是 $C$ 的一个*支撑超平面*，将整个集合 $C$ 留在其另一侧。

<!--en:d2333d33-->
![(a) 残差 $\mathbf{y}-\Pi_C(\mathbf{y})$ 与指向 $C$ 内的每个方向夹角均不小于 $90^\circ$，因此 $C$ 完全位于过 $\Pi_C(\mathbf{y})$ 的支撑直线另一侧。(b) 闭凸集上的投影绝不增大距离：$\|\mathbf{u}-\mathbf{v}\|\le\|\mathbf{x}-\mathbf{x}'\|$。](../img/mdl-opt-projection-inequality.svg)

<!--en:b44cc86a-->
让我们在贯穿示例上验证这条不等式。将 $\mathbf{y} = (3, 4)$ 投影到单位圆盘上时，残差为 $(2.4, 3.2) = 4\,(0.6, 0.8)$——再一次恰好等于乘子乘以外法向量。对任意满足 $\|\mathbf{x}\| \le 1$ 的 $\mathbf{x}$，

<!--en:9d0550fe-->
其中第一个不等号用到了 Cauchy–Schwarz 不等式 $\mathbf{u}^\top\mathbf{v} \le \|\mathbf{u}\|\,\|\mathbf{v}\|$。此处的支撑直线正是 $3x_1 + 4x_2 = 5$，也就是我们最近点示例中的那个超平面。

<!--en:e201122f-->
同样重要的是，钝角不等式也是*充分*的。假设某点 $\hat{\mathbf{x}} \in C$ 满足 :eqref:`eq_mdl-opt-proj-variational`，记 $\varphi(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$，其在 $\hat{\mathbf{x}}$ 处的梯度为 $\hat{\mathbf{x}} - \mathbf{y}$。由于凸可微函数总是位于其切平面上方（:numref:`sec_mdl-convexity`），我们有 $\varphi(\mathbf{x}) \ge \varphi(\hat{\mathbf{x}}) + (\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}})$。按假设最后一项对所有 $\mathbf{x} \in C$ 非负，因而在整个 $C$ 上均有 $\varphi(\mathbf{x}) \ge \varphi(\hat{\mathbf{x}})$，证明了 $\hat{\mathbf{x}} = \Pi_C(\mathbf{y})$。因此，:eqref:`eq_mdl-opt-proj-variational` *完整刻画*了投影。投影算法所需的每条性质都直接由此推导，首先便是投影绝不会拉大距离。

<!--en:642a6c04-->
**命题（投影具有非扩张性）**。*对于非空闭凸集 $C$ 以及所有 $\mathbf{x}, \mathbf{y} \in \mathbb{R}^n$，有*

<!--en:2d947fd4-->
**证明**。令 $\mathbf{u} = \Pi_C(\mathbf{x})$ 和 $\mathbf{v} = \Pi_C(\mathbf{y})$。将 :eqref:`eq_mdl-opt-proj-variational` 应用两次——先在 $\mathbf{x}$ 处取 $\mathbf{v} \in C$，再在 $\mathbf{y}$ 处取 $\mathbf{u} \in C$——得到

<!--en:f0a903c8-->
将这两条不等式相加得 $(\mathbf{x} - \mathbf{y} - (\mathbf{u} - \mathbf{v}))^\top(\mathbf{v} - \mathbf{u}) \le 0$，整理后由 Cauchy–Schwarz 不等式可得

<!--en:13a2457c-->
两边同除以 $\|\mathbf{u} - \mathbf{v}\|$ 即完成证明（当 $\|\mathbf{u} - \mathbf{v}\| = 0$ 时结论显然成立）。$\blacksquare$

<!--en:002a81d0-->
:numref:`fig_mdl-opt-projection-inequality` 的图 (b) 直观展示了这一性质：圆盘外的任意两点，其距离总不小于它们投影后的距离。此处 $C$ 的凸性至关重要。考虑非凸两点集 $C = \{-1, 1\}$：此时 $y = 0.01$ 投影到 $1$，而 $y = -0.01$ 投影到 $-1$，输入间距 $0.02$ 被放大成了输出间距 $2$；在 $y = 0$ 处投影甚至不唯一。非凸集上的投影既可能不连续，也可能多值。

<!--en:a93e0f23-->
### 投影梯度下降

<!--en:6b02b539-->
**投影梯度下降**（PGD）在每次梯度步后执行投影，将投影转化为迭代求解器：

<!--en:5fab0a77-->
由构造可知每一步迭代都保持可行。更妙的是，PGD 的不动点恰好就是约束平稳点。对任意可微 $f$、闭凸集 $C$ 与步长 $\eta > 0$，不动点方程 $\mathbf{x}^\star = \Pi_C(\mathbf{x}^\star - \eta \nabla f(\mathbf{x}^\star))$ 成立，当且仅当 $\mathbf{x}^\star \in C$ 对 $\mathbf{y} = \mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star)$ 满足钝角不等式 :eqref:`eq_mdl-opt-proj-variational`。消去 $\mathbf{x}^\star$ 并除以 $\eta > 0$ 后，该不等式化为

<!--en:e01cc0fe-->
直白地说，不存在可行的下降方向。这是一般性的约束一阶条件，当 $C = \mathbb{R}^n$ 时退化为 $\nabla f(\mathbf{x}^\star) = \mathbf{0}$。当 $f$ 为凸函数时，切平面不等式立即使该条件成为全局极小值的充分条件；当 $f$ 非凸时，它认证平稳性。而当 $C = \{\mathbf{x} : g_i(\mathbf{x}) \le 0\}$ 且可微凸函数 $g_i$ 满足 Slater 条件时，它与 KKT 条件等价。

<!--en:8764d31a-->
额外的投影步骤会拖慢梯度下降吗？令人惊喜的是并不会——非扩张性给出了一个三行证明。

<!--en:7a541b5f-->
**命题（PGD 收缩至少与 GD 一样快）**。*设 $C$ 非空、闭且凸，$f$ 二阶连续可微且对某 $0 < \mu \le L$ 满足 $\mu\mathbf{I} \preceq \nabla^2 f \preceq L\mathbf{I}$，$\mathbf{x}^\star$ 是 $f$ 在 $C$ 上的极小值点，且 $\eta > 0$。则 :eqref:`eq_mdl-opt-pgd` 的迭代点满足*

<!--en:203438c2-->
**证明**。(i) 因为 $\mathbf{x}^\star$ 是 PGD 的不动点，我们可以写为 $\mathbf{x}^\star = \Pi_C(\mathbf{b})$，其中 $\mathbf{b} = \mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star)$。(ii) 选取这样的 $\mathbf{b}$ 是关键一步：对 $\mathbf{x}_k - \eta\nabla f(\mathbf{x}_k)$ 和 $\mathbf{b}$ 应用非扩张性，即可彻底剥离投影算子，

<!--en:ad13a624-->
(iii) 对连接 $\mathbf{x}^\star$ 与 $\mathbf{x}_k$ 的线段应用微积分基本定理，有 $\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star) = \bar{\mathbf{H}}(\mathbf{x}_k - \mathbf{x}^\star)$，其中 $\bar{\mathbf{H}} = \int_0^1 \nabla^2 f(\mathbf{x}^\star + t(\mathbf{x}_k - \mathbf{x}^\star))\,dt$。该平均 Hessian 矩阵对称且所有特征值均落在 $[\mu, L]$ 中，因此 $\mathbf{I} - \eta\bar{\mathbf{H}}$ 的每个特征值都形如 $1 - \eta h$（$h \in [\mu, L]$），其绝对值至多为 $\rho$。从而右端至多为 $\rho\,\|\mathbf{x}_k - \mathbf{x}^\star\|$。$\blacksquare$

<!--en:79b0690d-->
一旦第 (ii) 步消去了投影，剩下的就完全是无约束梯度下降的收缩分析。对于二次函数 $f = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$，有 $\bar{\mathbf{H}} = \mathbf{A}$，第 (iii) 步恰好恢复了 :numref:`sec_mdl-gradient-based-optimization` 中的逐模态因子 $|1 - \eta\lambda_i(\mathbf{A})|$，只要 $0 < \eta < 2/L$ 它就严格小于 $1$。对于非强凸的 $L$-光滑凸函数 $f$，步长为 $\eta = 1/L$ 的 PGD 同样保持梯度下降的 $O(1/k)$ 目标值收敛速率 :cite:`Nesterov.2018`。

<!--en:732dfb84-->
让我们测试一下收缩因子 $\rho$ 在实践中究竟有多紧。考虑条件数为 $\kappa = 10^3$ 的病态二次函数 $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$，在半空间 $x_1 + x_2 \ge 1$（写作 $g(\mathbf{x}) = 1 - x_1 - x_2 \le 0$）上最小化。我们可以手工求解 KKT 条件：无约束极小值 $\mathbf{0}$ 不可行，因此约束必定活跃。平稳性 $(x_1, 1000\,x_2) - \lambda(1, 1) = \mathbf{0}$ 给出 $x_1 = \lambda$ 和 $x_2 = \lambda/1000$，代入 $x_1 + x_2 = 1$ 得 $\lambda^\star = 1000/1001 \approx 0.999$、$\mathbf{x}^\star = (1000/1001,\; 1/1001) \approx (0.999, 0.001)$ 以及 $p^\star = 500/1001 \approx 0.4995$。

<!--en:91a77350-->
现在以步长 $\eta = 0.0015$ 运行 PGD，这安全地低于稳定上限 $2/L = 0.002$。上述命题保证的每步收缩因子为 $\rho = \max(1 - \eta,\ |1 - 1000\,\eta|) = 0.9985$。从距 $\mathbf{x}^\star$ 为 $4.47$ 的 $(3, 4)$ 出发，该界预测最多需要 $\log(4.47 \times 10^6)/\log(1/\rho) \approx 10{,}200$ 步才能达到 $10^{-6}$ 的距离。下面的代码运行 PGD，并检查最坏单步比值、实际步数、每步开始撞上边界的时刻、沿边界的收缩比以及最终梯度。

<!--en:c50285cf-->
最大的单步比值 $0.9977$ 非常接近 $\rho = 0.9985$，说明最坏单步界几乎是紧的。然而总步数却令人惊喜：只需 $738$ 步，而非 $10{,}200$ 步。打印出的诊断结果揭示了原因——轨迹分为两个截然不同的阶段。在第一阶段，首步之后约束便处于非活跃状态：陡峭坐标 $x_2$ 在几十次迭代内迅速坍缩，而平坦坐标 $x_1$ 则像无约束梯度下降一样每步按因子 $1 - \eta$ 缓慢向内移动。从 $x_1 = 3$ 走到边界直线大约需要 $\log 3 / \eta \approx 730$ 步。从第 $733$ 步起，每次更新都会撞上边界并被投影到直线 $x_1 + x_2 = 1$ 上。沿该直线，二次函数的曲率为 $(1 + 1000)/2 = 500.5$，因此到 $\mathbf{x}^\star$ 的距离每步按 $1 - 500.5\,\eta = 0.249$ 收缩——这正是沿直线做一维梯度下降的精确速率——只需再走寥寥几步便结束运行。虽然 $\rho$ 必须防范平面上任何位置的最坏曲率，但一旦约束变为活跃，就只有*沿边界*的曲率起作用。最后注意终止时的梯度：$(0.999, 0.999) = \lambda^\star(1, 1) = -\lambda^\star\nabla g$。它远非为零，而是把我们手工推导出的乘子 $\lambda^\star = 1000/1001$ 直接交还给了我们。

<!--en:1be411be-->
只要 $\Pi_C$ 计算代价低廉，PGD 就是主力算法。非负约束到非负象限的投影只需将负元素置零，而对权重矩阵各行施加的最大范数约束只需在每次更新后将每行缩放到球内。深度学习中最著名的应用或许是通过投影梯度上升生成对抗样本：在 $\|\boldsymbol{\delta}\|_\infty \le \epsilon$ 下优化输入扰动 $\boldsymbol{\delta}$，投影只需将每个元素裁剪到 $[-\epsilon, \epsilon]$ :cite:`Madry.Makelov.Schmidt.ea.2018`。请注意，梯度裁剪虽然也用到了球投影，但它投影的是*梯度向量*而非参数本身，因此它并不是针对权重约束的 PGD（练习 :exref:`ex_mdl-constrained-projected-fixed-points` 凸显了这一区别）。裁剪真正实现的是在曲率随梯度增大的区域保持步长安全（:numref:`subsec_mdl-relaxed-smoothness`）。

<!--en:09ad72b6-->
### 单纯形上的投影

<!--en:80593b7c-->
注意力权重与类别概率位于**概率单纯形** $\Delta = \{\mathbf{x} : \mathbf{x} \ge 0,\; \sum_i x_i = 1\}$ 上。给定实数分数向量 $\mathbf{y}$，如何找到 $\Delta$ 上的最近点？问题

<!--en:e2a099d1-->
是一个小型**二次规划**（QP）——仿射约束下的凸二次目标——KKT 条件将其归结为求单个标量。为求和约束引入乘子 $\tau$，为非负约束 $-x_i \le 0$ 引入乘子 $\lambda_i \ge 0$。平稳性给出 $x_i - y_i + \tau - \lambda_i = 0$，互补松弛性将坐标分为两组：凡是 $x_i > 0$ 处必有 $\lambda_i = 0$，从而 $x_i = y_i - \tau$；凡是 $x_i = 0$ 处平稳性给出 $\lambda_i = \tau - y_i$，对偶可行性 $\lambda_i \ge 0$ 则迫使 $y_i \le \tau$。合并两种情形得到

<!--en:a7567159-->
换言之，向单纯形投影只需将每个分数统一向下平移同一阈值 $\tau$，再把负结果裁剪为零。奇妙的是，这一阈值公式对*任意* $\tau$ 都自动满足平稳性、互补松弛性、对偶可行性与非负性；唯独单位和预算 $\sum_i x_i = 1$ 将 $\tau$ 唯一锁定。由于左端 $\varphi(\tau) = \sum_i \max(y_i - \tau, 0)$ 连续、分段线性，且在其为正处严格递减，方程 $\varphi(\tau) = 1$ 存在唯一解 $\tau$。

<!--en:511c9c0a-->
一次快速手算即可看出如何求 $\tau$。取已排好序的向量 $\mathbf{y} = (0.9, 0.5, -0.2)$，猜测最大的 $k$ 个分数在裁剪后仍大于零。于是预算 $\sum_{j \le k}(y_j - \tau) = 1$ 预测出候选阈值 $\tau_k = (\sum_{j \le k} y_j - 1)/k$，只有当第 $k$ 个分数严格大于 $\tau_k$ 时该猜测才自洽：

<!--en:4174c0d5-->
* $k = 1$：$\tau_1 = -0.1$，且 $y_1 = 0.9 > \tau_1$；

<!--en:458a2c11-->
* $k = 2$：$\tau_2 = 0.2$，且 $y_2 = 0.5 > \tau_2$；

<!--en:ab7ce4bb-->
* $k = 3$：$\tau_3 \approx 0.067$，但 $y_3 = -0.2 < \tau_3$。

<!--en:caabe2a3-->
最大的有效选择是 $k = 2$，给出 $\tau = 0.2$ 与 $\mathbf{x}^\star = (0.7, 0.3, 0)$（:numref:`fig_mdl-opt-simplex-threshold`）。作为对比，对同一组分数应用 softmax 得到 $(0.50, 0.33, 0.17)$，每个分量都严格为正。

<!--en:88237bd5-->
![(a) 中 $\mathbf{y}=(0.9,0.5,-0.2)$ 在概率单纯形上的投影：每个分数下移阈值 $\tau=0.2$ 并于零处裁剪，其中 $\tau$ 由 $\sum_i x_i=1$ 唯一确定。(b) 中对同一组分数应用 softmax，使每个坐标保持严格为正。](../img/mdl-opt-simplex-threshold.svg)

<!--en:4054936f-->
两条简单观察即可将上述手算化为通用算法。第一，*支撑集* $\{i : x_i^\star > 0\}$ 始终由最大的若干分数构成：若 $y_i > y_j$ 且 $x_j^\star > 0$，则 $x_i^\star \ge y_i - \tau > y_j - \tau = x_j^\star > 0$。（*活跃*符号约束对应其余为零的坐标。）第二，一旦将分数排好序为 $u_1 \ge \cdots \ge u_n$，检验 $u_k > \tau_k$ 对不超过真实支撑集大小的所有 $k$ 都成立，而超出后均失效。事实上，整理 $u_k > \tau_k$ 得 $\sum_{j < k}(u_j - u_k) < 1$，这正是 $\varphi(u_k) < 1 = \varphi(\tau)$；因 $\varphi$ 严格递减，它等价于 $u_k > \tau$。因此我们对 $\mathbf{y}$ 排序，选出满足 $u_k > \tau_k$ 的最大 $k$，并令 $\tau = \tau_k$，总耗时 $O(n \log n)$ :cite:`Held.Wolfe.Crowder.1974,Duchi.Shalev-Shwartz.Singer.ea.2008`。

<!--en:460011a7-->
当应用于注意力分数时，这种单纯形投影被称为 *sparsemax* :cite:`Martins.Astudillo.2016`，因为它会给低分位置分配精确为零的权重。softmax 与 sparsemax 仅相差一项正则化：展开平方距离可知，sparsemax 在 $\Delta$ 上最大化 $\mathbf{y}^\top\mathbf{x} - \tfrac12\|\mathbf{x}\|^2$，而 softmax 最大化 $\mathbf{y}^\top\mathbf{x} + H(\mathbf{x})$，把二次惩罚换成了 Shannon 熵（:numref:`sec_mdl-lagrangian-duality`）。

<!--en:8734eafe-->
每当我们实现一个投影算子时，验证其输出都是好习惯。KKT 残差是自然的首选检验，但我们必须小心哪些残差才真正具有区分力。下面的代码单元在算出的 $\tau$ 以及扰动值 $\tau + 0.3$ 处分别测试六个随机分数，随后检验来自钝角不等式 :eqref:`eq_mdl-opt-proj-variational` 的最优性凭证。由于 :eqref:`eq_mdl-opt-proj-variational` 的左端关于 $\mathbf{x}$ 是仿射的，它在 $\Delta$ 上的最大值必在顶点处取到，因此检验 $n$ 个标准基向量 $\mathbf{e}_i$ 就足以认证整个单纯形。

<!--en:b2effafc-->
六个坐标中通常有三到五个被置为精确的零；它们正是活跃的非负约束，各自带有正乘子 $\tau - y_i$。注意这个诊断陷阱：无论对正确的还是错误的 $\tau$，平稳性、互补松弛性与对偶可行性在舍入误差范围内全都通过。唯有求和约束能抓出错误，因此仅检查前三个残差无法确认解的正确性。而顶点凭证可以做到：看到 $\max_i (\mathbf{y} - \mathbf{x}^\star)^\top(\mathbf{e}_i - \mathbf{x}^\star) \le 0$ 在舍入误差范围内成立，就证明了单纯形上没有任何点更接近 $\mathbf{y}$。

<!--en:1529c3d8-->
## 近端算子与坐标下降

<!--en:3f65a794-->
### 软阈值化与近端算子

<!--en:c18103f7-->
硬边界并不是控制权重的唯一途径。**lasso** :cite:`Tibshirani.1996` 用加在最小二乘损失上的带尖角 $\ell_1$ 惩罚取代了硬边界墙：

<!--en:3f97adc0-->
其极小值点通常会将许多坐标置为精确的零。我们特意把惩罚权重记作 $\lambda$，因为它的作用就像范数约束 $\|\mathbf{w}\|_1 \le c$ 的拉格朗日乘子：$F$ 的每个极小值点也在其所耗用的 $\ell_1$ 预算 $c$ 下最小化最小二乘损失，反之每个预算 $c > 0$ 也对应某个惩罚系数 $\lambda$。:numref:`subsec_mdl-weight-decay-duality` 将对 lasso 和 $\ell_2$ 权重衰减一并证明这两个方向。

<!--en:97537f1d-->
为了观察数值行为，我们在 $\mathbb{R}^8$ 中预设一个带有五个零坐标的稀疏向量 $\mathbf{w}$，生成 $n = 100$ 条含噪线性观测，并设 $\lambda = 3$。步长取 $\eta = 1/L$，其中 $L = \lambda_{\max}(\mathbf{A}^\top\mathbf{A})$ 是 $\mathbf{A}^\top\mathbf{A}$ 的最大特征值，即最小二乘项的光滑常数。

<!--en:06eb0212-->
这里 $L$ 通常落在 $130$ 到 $190$ 之间，而 $\mathbf{A}$ 各列的平方范数 $\|\mathbf{a}_j\|^2$ 约在 $100$ 左右。

<!--en:d8237e1b-->
最容易想到的算法是次梯度下降。回顾 :numref:`sec_mdl-convexity`，$|w|$ 在 $w \neq 0$ 处的次梯度为 $\mathrm{sign}(w)$，在尖角 $w = 0$ 处则是整个区间 $[-1, 1]$。每步选取 $\mathrm{sign}(\mathbf{w})$ 即得更新 $\mathbf{w} \leftarrow \mathbf{w} - \eta\left(\mathbf{A}^\top(\mathbf{A}\mathbf{w} - \mathbf{b}) + \lambda\,\mathrm{sign}(\mathbf{w})\right)$。它能恢复这五个零吗？

<!--en:bd403d4e-->
它完全无法产生精确的零。没有任何坐标落到零上，那五个*零分量*（预设为零的坐标）几乎每次迭代都在翻转符号，以大约 $\eta\lambda$ 的振幅来回跳动。罪魁祸首正是零点处的尖角。在真实的 lasso 解处，光滑梯度在零分量上的幅值严格小于 $\lambda$。因此在零点附近，惩罚项 $-\eta\lambda\,\mathrm{sign}(w_j)$ 主导了更新步，每次都把该坐标踢过零点约 $\eta\lambda$ 的距离。由于次梯度下降每步只能从区间 $[-\lambda, \lambda]$ 中选定单一斜率，固定步长永远无法稳定在恰好抵消光滑梯度的那个斜率上。

<!--en:2a6d8839-->
疗法很简单：与其把带尖角的惩罚线性化，不如*精确*处理它。先从一维出发，在 $x \in \mathbb{R}$ 上最小化 $\lambda|x| + \tfrac12(x - z)^2$。由于目标函数是凸的，$x$ 最优当且仅当 $0$ 属于其全部次梯度构成的集合：

<!--en:2b775dc5-->
* 若 $x \neq 0$，目标函数在 $x$ 处可微，因此 $\lambda\,\mathrm{sign}(x) + x - z = 0$。当 $x > 0$ 时得 $x = z - \lambda$，要求 $z > \lambda$；当 $x < 0$ 时得 $x = z + \lambda$，要求 $z < -\lambda$。

<!--en:1e8a04c0-->
* 若 $x = 0$，次梯度构成区间 $[-\lambda, \lambda] - z$，它包含 $0$ 当且仅当 $|z| \le \lambda$。

<!--en:88aca6e5-->
这两种情形划分了整条实数轴，合并为**软阈值化**（soft-thresholding）：

<!--en:4cb4e898-->
任何幅值不超过 $\lambda$ 的输入都被直接拉到精确的零，而更大的输入则朝零收缩 $\lambda$。例如，当 $\lambda = 0.7$ 时，$z = 0.5$ 映射到 $0$，$z = 2$ 映射到 $1.3$，$z = -2$ 映射到 $-1.3$（:numref:`fig_mdl-opt-soft-threshold`）。正是这个死区 $[-\lambda, \lambda]$ 让 $\ell_1$ 正则化产生精确稀疏性，而 $\ell_2$ 正则化只会将权重向零收缩，却永远不会将它们置零。

<!--en:124f61ce-->
![$\lambda = 0.7$ 时的软阈值化 $\mathrm{prox}_{\lambda|\cdot|}(z)$（实线）。死区 $[-\lambda, \lambda]$ 内的输入映射到 $0$（如 $z = 0.5$），其余输入均朝 $0$ 移动 $\lambda$（如 $z = 2$）。虚线为恒等映射。点线为平方惩罚 $\tfrac12 x^2$ 对应的映射，它将每个输入减半，除 $z = 0$ 外不将任何值置零。](../img/mdl-opt-soft-threshold.svg)

<!--en:ba42acd8-->
软阈值化只是更一般运算的一个特例。函数 $\psi$ 的**近端算子**（proximal operator）在降低 $\psi(\mathbf{x})$ 与保持靠近参考点 $\mathbf{z}$ 之间做出权衡：

<!--en:6ceb6e5b-->
该映射对每个*恰当闭凸*函数 $\psi$ 都是良定义的——即凸函数、取值于 $\mathbb{R} \cup \{+\infty\}$、至少在某处有限，且上方图为闭集。在这些条件下，:eqref:`eq_mdl-opt-prox` 中的目标是 $1$-强凸的，因而存在唯一极小值点 :cite:`Parikh.Boyd.2014`。

<!--en:93a4d220-->
三个特例揭示了近端算子如何统一我们已熟知的概念：

<!--en:88cc9f1d-->
* 当 $\psi = 0$ 时，近端算子就是恒等映射。

<!--en:3c483480-->
* 当 $\psi$ 是闭凸集 $C$ 的*指示函数*（在 $C$ 上取 $0$，在外部取 $+\infty$）时，任何极小值点必位于 $C$ 内，因此近端算子退化为欧氏投影 $\mathrm{prox}_\psi = \Pi_C$。近端算子正是将投影从集合推广到了函数。

<!--en:d11e8a0c-->
* 当 $\psi = \lambda\|\cdot\|_1$ 时，目标函数在各坐标间完全可分，因此近端算子逐坐标执行软阈值化 :eqref:`eq_mdl-opt-soft-threshold`。

<!--en:a61c63d7-->
练习 :exref:`ex_mdl-constrained-group-lasso-prox` 推导了欧氏范数的近端算子，它可以一次将整块权重置零；练习 :exref:`ex_mdl-convexity-moreau-decomposition` 则表明，范数的近端算子与其对偶球上的投影之和恰好等于恒等映射。

<!--en:62e1f35c-->
### 近端梯度下降

<!--en:bdb3a728-->
lasso 目标具有复合形式 $F = s + \psi$，结合了光滑损失 $s$ 与近端算子计算低廉的非光滑惩罚 $\psi$。设 $s$ 为凸函数且梯度 $L$-Lipschitz 连续，$\psi$ 恰当闭凸，且 $0 < \eta \le 1/L$。由下降引理（:numref:`sec_mdl-gradient-based-optimization`，取 $1/\eta \ge L$），$s$ 被二次模型 $s(\mathbf{x}_k) + \nabla s(\mathbf{x}_k)^\top(\mathbf{x} - \mathbf{x}_k) + \tfrac{1}{2\eta}\|\mathbf{x} - \mathbf{x}_k\|^2$ 从上方界住。我们不对 $\psi$ 做线性化，而是将 $s$ 的二次上界与*精确的* $\psi$ 一并最小化。配方可知，其极小值点为

<!--en:35f13d69-->
即先对光滑部分执行一步普通梯度步，再对带尖角部分执行一步近端步。反复迭代这一更新

<!--en:e22965fb-->
即得**近端梯度下降**，当 $\psi = \lambda\|\cdot\|_1$ 时称为 **ISTA**（迭代收缩阈值算法，iterative shrinkage-thresholding algorithm）。它同时涵盖投影梯度下降（取 $\psi$ 为 $C$ 的指示函数）与普通梯度下降（取 $\psi = 0$）。

<!--en:ede157e7-->
即便 $F$ 不可微，步长 $\eta = 1/L$ 的近端梯度下降仍能达到与光滑梯度下降相同的 $O(1/k)$ 速率：$F(\mathbf{x}_k) - F^\star \le L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2/(2k)$（:citet:`Beck.Teboulle.2009`，定理 3.1）。此外，若 $s$ 二阶连续可微且 $\mu$-强凸（$\mu\mathbf{I} \preceq \nabla^2 s$），我们的 PGD 收缩证明可以原样照搬，因为它只需用到 $\mathbf{x}^\star$ 是不动点以及 $\mathrm{prox}_{\eta\psi}$ 像 $\Pi_C$ 一样具有非扩张性（练习 :exref:`ex_mdl-convexity-accelerated-proximal-gradient` 证明了这一点）。

<!--en:d427314f-->
对于 lasso，近端步就是阈值为 $\eta\lambda$ 的软阈值化，它将零点 $\eta\lambda$ 范围内的每个坐标直接拉到零。该阈值恰好匹配次梯度下降来回抖动的振幅，因此 ISTA 应当能将零分量稳稳锁定在零。让我们验证一下。

<!--en:fce9cfda-->
经过同样的五十次迭代——每步计算代价与次梯度下降完全相同——ISTA 恢复了精确支撑集，将全部五个零分量置零并保留三个活跃分量为非零。这三个分量落在预设真实值的约 $0.05$ 范围内；它们无法再更接近，因为 $\ell_1$ 惩罚甚至会把真实 lasso 解本身也朝零收缩约 $\lambda/\|\mathbf{a}_j\|^2 \approx 0.03$。

<!--en:4d9571de-->
### 坐标下降

<!--en:d78978af-->
初次阅读时可跳过本小节：坐标下降是求解 lasso 的标准方法，但并非神经网络的训练方式。

<!--en:d357e652-->
在 lasso 上，固定其余所有坐标而仅沿单个坐标 $w_j$ 最小化，恰好归结为我们刚刚解出的一维问题。令 $\mathbf{r}_{-j} = \mathbf{b} - \sum_{i \neq j}\mathbf{a}_i w_i$ 为去掉坐标 $j$ 后的残差。第 $j$ 个子问题 $\tfrac12\|\mathbf{a}_j w_j - \mathbf{r}_{-j}\|^2 + \lambda|w_j|$ 除去加性常数外等于 $\|\mathbf{a}_j\|^2\left(\tfrac12(w_j - c_j/\|\mathbf{a}_j\|^2)^2 + (\lambda/\|\mathbf{a}_j\|^2)|w_j|\right)$，其中 $c_j = \mathbf{a}_j^\top\mathbf{r}_{-j}$。阈值为 $\lambda/\|\mathbf{a}_j\|^2$ 的软阈值化给出其闭式解：

<!--en:c804bd73-->
每当某个特征与当前残差的相关性 $c_j$ 的幅值不超过 $\lambda$ 时，其权重立即被置零。按这一更新循环遍历各个坐标，正是广受欢迎的 `glmnet` 软件包背后的核心算法 :cite:`Friedman.Hastie.Tibshirani.2010`。通过在每次坐标更新后增量更新残差，对全部 $d$ 个坐标完整扫描一轮的代价与一次梯度计算相当。

<!--en:e2cf5614-->
同样的原理适用于任何具有逐坐标光滑常数 $L_j$ 的可微目标 $f$：

<!--en:a3a5856d-->
对 $t$ 最小化该二次上界，即得**坐标下降**更新

<!--en:fef6bcd5-->
由于 $L_j$ 度量的是沿单一坐标轴的曲率，它可能远小于全局光滑常数 $L$，从而允许更大的步长：在我们的 lasso 问题中，$L_j = \|\mathbf{a}_j\|^2 \approx 100$，而 $L \in [130, 190]$。对于正定二次函数 $f(\mathbf x)=\tfrac12\mathbf x^\top\mathbf{A}\mathbf x-\mathbf b^\top\mathbf x$，该上界在 $L_j = A_{jj}$ 时是精确的，更新

<!--en:af85d9c1-->
恰好沿坐标 $j$ 精确最小化 $f$。循环扫描所有坐标就恢复了求解 $\mathbf{A}\mathbf x = \mathbf b$ 的经典 Gauss–Seidel 迭代。

<!--en:3ac6ec87-->
同代价下，一轮坐标扫描比一步 ISTA 快多少？让我们统计在 lasso 问题上，两种方法各自需要扫描数据多少遍才能将目标间隙 $F(\mathbf{w}) - F^\star$ 压到 $10^{-8}$ 以下。

<!--en:a811257b-->
在对数图上，两种方法都绘出直线——即线性收敛——但坐标下降的斜率陡峭得多，通常只需四到六轮扫描就能达到 $10^{-8}$ 的间隙，而 ISTA 需要十余步到二十五步。本节已证明的结论并未预测出这一具体加速比。坐标下降最紧的速率是在随机选取坐标时证明的 :cite:`Nesterov.2012`；像我们这样的循环扫描同样有收敛速率保证，只是常数较弱 :cite:`Beck.Tetruashvili.2013`。

<!--en:4bd45453-->
坐标下降确实有一个重要局限。如果非光滑尖角在坐标间不可分，坐标下降可能会卡在远离最优点的位置：对于 $f(x, y) = \max(|x|, |y|)$ 在 $(1, 1)$ 处，单独沿 $x$ 或单独沿 $y$ 移动都无法降低 $f$，尽管全局极小值 $0$ 就在原点。坐标下降在 lasso 上之所以奏效，正是因为非光滑惩罚 $\lambda\sum_j |w_j|$ 在坐标间可分 :cite:`Tseng.2001`。对于稀疏线性模型与分块交替最小化，它依然是首选方法。但在训练稠密神经网络时它并无用武之地，因为现代加速器专为并行矩阵乘法而设计，而非串行标量更新。

<!--en:7d63bb3a-->
留意贯穿本节的一条规律：每次想要乘子时，我们都先求解 $\mathbf{x}$。在 :numref:`sec_mdl-lagrangian-duality` 中，我们将把问题反过来，探讨如何*直接*求解乘子——以及任意一组乘子如何提供凭证，证明没有任何可行点能超越给定的下界。我们的裁剪示例（$\lambda^\star = 4$ 与 $p^\star = 8$）将成为那一节的开篇案例。

<!--en:30ac03ff-->
## 小结

<!--en:b098ac35-->
在约束最优点处，梯度不必为零；相反，不存在任何可行方向可以降低目标函数。对于满足 $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$ 的单条等式约束，这意味着存在拉格朗日乘子 $\nu$ 使 $\nabla f + \nu\nabla h = \mathbf{0}$，它度量了解顶向约束边界的力度。加入不等式约束后即得四条 KKT 条件，其中对偶可行性（$\lambda_i \ge 0$）强制施加单向边界墙，互补松弛性（$\lambda_i g_i = 0$）将每条非活跃约束的乘子置零。对于凸问题，每个 KKT 点都是全局极小值；在约束规范（如 LICQ 或 Slater 条件）下，每个极小值也都是 KKT 点。

<!--en:6f2ced4d-->
为了以迭代方式计算约束解，投影梯度下降在每次梯度步后接一次欧氏投影 $\Pi_C$。由于闭凸集上的投影唯一、由钝角不等式刻画且具有非扩张性，投影梯度下降保持了无约束梯度下降的收敛速率。到球体、半空间与概率单纯形上的投影均归结为求解单个标量乘子。最后，近端算子将投影从集合推广到了非光滑函数：软阈值化是 $\lambda|\cdot|$ 的近端算子，ISTA 与坐标下降均借助它来求解 lasso，并产生次梯度下降无法得到的精确零点。

<!--en:2294243a-->
## 练习

<!--en:f75c9832-->
1. **退化约束**。拉格朗日条件 :eqref:`eq_mdl-opt-lagrange-condition` 与 KKT 条件 :eqref:`eq_mdl-opt-kkt` 仅在约束规范成立时才必然在极小值处满足。以下每个问题都违反了其中一条。
    1. 在 $\mathbb{R}^3$ 上最小化 $f(\mathbf{x}) = x_1 + x_2^2$，受约束于 $h_1(\mathbf{x}) = x_3 = 0$ 与 $h_2(\mathbf{x}) = x_3 - x_1^2 = 0$。证明可行集是一条直线，求出极小值点，并证明两个约束梯度在各处均非零。证明在极小值点处不存在乘子 $\nu_1, \nu_2$ 满足 $\nabla f + \nu_1 \nabla h_1 + \nu_2 \nabla h_2 = \mathbf{0}$。用另外两条等式约束描述同一条直线，使得乘子存在。约束规范究竟是可行集的性质，还是描述该集合的函数的性质？
    1. 在 $\mathbb{R}$ 上最小化 $f(x) = x$，受约束于 $x^2 \le 0$。求 $p^\star$，并证明在极小值点处不存在 $\lambda \ge 0$ 满足 KKT 平稳性条件。LICQ 与 Slater 条件中哪一条失效？请分别解释原因。
    1. 在 $\mathbb{R}$ 上最小化 $f(x) = x$，受约束于重复写两次的 $-x \le 0$，即 $g_1(x) = g_2(x) = -x$。证明 LICQ 失效而 Slater 条件成立。求出在极小值点处满足 KKT 条件的所有数对 $(\lambda_1^\star, \lambda_2^\star)$。在松弛约束 $-x \le u_1$ 与 $-x \le u_2$ 下计算最优值 $p^\star(u_1, u_2)$，并验证每对 KKT 乘子对所有 $\mathbf{u}$ 都满足 $p^\star(\mathbf{u}) \ge p^\star(\mathbf{0}) - \boldsymbol{\lambda}^{\star\top}\mathbf{u}$。$p^\star$ 在 $\mathbf{0}$ 处可微吗？什么取代了关系式 $\boldsymbol{\lambda}^\star = -\nabla p^\star(\mathbf{0})$？
   :exlabel:`ex_mdl-constrained-degenerate-constraints`

<!--en:ad250440-->
1. **投影不动点**。对于闭凸集 $C$，无论步长 $\eta > 0$ 取何值，投影梯度下降 :eqref:`eq_mdl-opt-pgd` 的不动点都恰好是约束平稳点。
    1. 设 $C = \{\mathbf{x} : \mathbf{x} \ge 0\}$。证明 $\mathbf{x}^\star$ 是不动点，当且仅当对每个坐标 $i$，要么 $\partial f / \partial x_i (\mathbf{x}^\star) = 0$ 且 $x_i^\star \ge 0$，要么 $\partial f / \partial x_i (\mathbf{x}^\star) > 0$ 且 $x_i^\star = 0$。证明这些条件正是约束 $-x_i \le 0$ 的 KKT 条件，并用 $\nabla f(\mathbf{x}^\star)$ 表示乘子。
    1. 梯度裁剪的更新为 $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\,\Pi_{B_c}(\nabla f(\mathbf{x}_k))$，其中 $B_c = \{\mathbf{z} : \|\mathbf{z}\| \le c\}$。求该更新的不动点，并与投影到参数球 $\{\mathbf{x} : \|\mathbf{x}\| \le r\}$ 上的投影梯度下降的不动点做比较。这两种更新中哪一种求解的是约束优化问题？
    1. 二值权重将参数限制在非凸集合 $C = \{-1, 1\}$ 上，向 $C$ 投影即舍入到较近元素（等距时取 $1$）。设 $f(x) = \tfrac12 (x - a)^2$，其中 $0 < a < 1$。对于哪些步长 $x = 1$ 是 :eqref:`eq_mdl-opt-pgd` 的不动点，哪些步长下 $x = -1$ 是不动点？当 $\eta$ 超出这两个范围时，迭代序列会如何演化？哪个点在 $C$ 上最小化 $f$？这两个点中是否存在某个点对所有 $x \in C$ 满足 $f'(x^\star)(x - x^\star) \ge 0$？不动点论证中的哪一步对该集合失效了？
    1. 在半空间 PGD 代码单元中将步长从 $0.0015$ 改为 $\eta = 2.2/1000$ 并运行。投影是非扩张的，为何运行仍然发散？收缩命题中的哪个因子超过了 $1$？
   :exlabel:`ex_mdl-constrained-projected-fixed-points`

<!--en:96f784cf-->
1. [code] **Sparsemax 与 $\ell_1$ 球**。函数 `project_simplex` 计算单纯形投影 :eqref:`eq_mdl-opt-simplex`，即 sparsemax；其第一个输出为投影后的向量。
    1. 证明给每个分数加上同一个常数不改变投影结果。将分数除以温度 $T > 0$，设 $u_1 > u_2$ 为 $\mathbf{y}$ 中最大的两个元素。证明 $\mathbf{y} / T$ 的投影为独热向量当且仅当 $T \le u_1 - u_2$，并求 $T \to \infty$ 时的极限。对十个标准正态随机分数，绘制 $\mathbf{y} / T$ 的投影中非零元素个数随 $T$ 变化的曲线。
    1. 设 $S$ 为 $\mathbf{x}^\star$ 的支撑集，并假设没有任何 $y_i$ 等于阈值 $\tau$。由 :eqref:`eq_mdl-opt-simplex` 推导 Jacobian 矩阵 $\partial \mathbf{x}^\star / \partial \mathbf{y}$ :cite:`Martins.Astudillo.2016`，并用中心有限差分加以检验。对于长度为 $n$ 的输入，通过 sparsemax 反向传播需要多少次算术运算？
    1. 证明到 $\ell_1$ 球 $\{\mathbf{x} : \|\mathbf{x}\|_1 \le z\}$ 上的投影保持 $\mathbf{y}$ 的符号，且当 $\|\mathbf{y}\|_1 > z$ 时等于 $\mathrm{sign}(\mathbf{y}) \odot z\,\Pi_\Delta(|\mathbf{y}| / z)$ :cite:`Duchi.Shalev-Shwartz.Singer.ea.2008`。使用 `project_simplex` 实现该投影。用变分不等式 $(\mathbf{y} - \hat{\mathbf{x}})^\top(\mathbf{x} - \hat{\mathbf{x}}) \le 0$ 在 $2n$ 个点 $\pm z\,\mathbf{e}_i$ 处检验并认证结果。为何检验这些点就足够了？

<!--en:4f2ce876-->
1. **球面上的二阶条件**。● 拉格朗日条件是一阶条件，无法区分极小值与鞍点。二阶检验必须计入约束本身的曲率。
    1. 设 $f$ 和 $h$ 二阶连续可微，且 $\mathbf{x}^\star$ 配合乘子 $\nu^\star$ 满足 :eqref:`eq_mdl-opt-lagrange-condition`。对 $\{h = 0\}$ 上满足 $\mathbf{x}(0) = \mathbf{x}^\star$ 与 $\dot{\mathbf{x}}(0) = \mathbf{v}$ 的每条曲线 $\mathbf{x}(t)$，证明

       $$\left.\frac{d^2}{dt^2} f(\mathbf{x}(t))\right|_{t=0} = \mathbf{v}^\top \nabla^2_{\mathbf{x}} \mathcal{L}(\mathbf{x}^\star, \nu^\star)\, \mathbf{v},$$

       采用拉格朗日函数 :eqref:`eq_mdl-opt-lagrangian-eq`。由此推出在局部极小值处对每个切方向 $\mathbf{v}$ 有 $\mathbf{v}^\top \nabla^2_{\mathbf{x}} \mathcal{L}\, \mathbf{v} \ge 0$。为何单用 $f$ 的 Hessian 矩阵做检验是错误的？反之，在切空间上正定蕴含严格局部极小值（:citet:`Nocedal.Wright.2006`，第 12 章）。
    1. 设 $\mathbf{A}$ 为对称矩阵，具有互异特征值 $a_1 < a_2 < \cdots < a_n$ 与单位特征向量 $\mathbf{q}_1, \ldots, \mathbf{q}_n$，在 $\mathbf{x}^\top \mathbf{x} = 1$ 的约束下最小化 $f(\mathbf{x}) = \mathbf{x}^\top \mathbf{A} \mathbf{x}$。证明拉格朗日点为 $\pm \mathbf{q}_i$ 且 $\nu^\star = -a_i$，并求 $\nabla^2_{\mathbf{x}} \mathcal{L}$ 在 $\mathbf{q}_i$ 处切空间上的特征值。哪些拉格朗日点是局部极小值，哪些是局部极大值，哪些是鞍点？$\mathbf{q}_i$ 有多少个线性无关的下降方向？
    1. 到球面上的投影梯度下降 $\mathbf{x} \leftarrow (\mathbf{x} - \eta \nabla f(\mathbf{x})) / \|\mathbf{x} - \eta \nabla f(\mathbf{x})\|$ 投影到了一个非凸集合上。证明对该 $f$ 而言，它正是 $\mathbf{I} - 2\eta \mathbf{A}$ 的幂迭代。设 $a_1 + a_n > 0$。从随机起点出发，迭代点 $\mathbf{x}_k$ 与函数值 $f(\mathbf{x}_k)$ 会如何变化？答案如何依赖于 $\eta > 0$？

<!--en:d77d2b57-->
1. **分块软阈值化（group lasso）**。作用于整个向量的惩罚 $\lambda\|\mathbf{w}\|_2$ 仅在 $\mathbf{w} = \mathbf{0}$ 处存在尖角。它在 $\mathbf{w} \neq \mathbf{0}$ 处的次梯度为 $\mathbf{w}/\|\mathbf{w}\|$，在 $\mathbf{0}$ 处则是单位球内的所有向量（乘以 $\lambda$）。
    1. 证明 $\mathrm{prox}_{\lambda\|\cdot\|_2}(\mathbf{z}) = \max\left(0,\; 1 - \lambda/\|\mathbf{z}\|\right)\mathbf{z}$。
    1. 将其零模式与逐坐标软阈值化 :eqref:`eq_mdl-opt-soft-threshold` 做比较。分块近端算子何时返回精确的 $\mathbf{0}$？它能否仅将一块中的单个坐标置零？
    1. 对网络中各隐藏单元 $u$ 的出边权重向量 $\mathbf{w}_u$ 求和所得的惩罚 $\lambda\sum_u\|\mathbf{w}_u\|_2$，会对网络产生什么作用？
    1. [code] 在二维网格上通过暴力最小化检验 (a)，取 $\lambda = 1$，分别测试 $\mathbf{z} = (0.3, 0.4)$ 与 $\mathbf{z} = (3, 4)$。答案分别为 $\mathbf{0}$ 和 $(2.4, 3.2)$；$(2.4, 3.2)$ 在本节的何处出现过？
   :exlabel:`ex_mdl-constrained-group-lasso-prox`

<!--en:48a48c5d-->
1. **Moreau 分解**。● $\psi$ 的*凸共轭*定义为 $\psi^*(\mathbf{y}) = \sup_{\mathbf{x}}\left(\mathbf{y}^\top\mathbf{x} - \psi(\mathbf{x})\right)$。对于恰当闭凸函数 $\psi$，有两条性质将它与近端算子 :eqref:`eq_mdl-opt-prox` 联系起来：$\mathbf{x} = \mathrm{prox}_\psi(\mathbf{z})$ 当且仅当 $\mathbf{z} - \mathbf{x} \in \partial \psi(\mathbf{x})$（次梯度集合），且 $\mathbf{y} \in \partial \psi(\mathbf{x})$ 当且仅当 $\mathbf{x} \in \partial \psi^*(\mathbf{y})$ :cite:`Parikh.Boyd.2014`。
    1. 推导 Moreau 分解 $\mathbf{z} = \mathrm{prox}_\psi(\mathbf{z}) + \mathrm{prox}_{\psi^*}(\mathbf{z})$。
    1. $\psi = \lambda\|\cdot\|_1$ 的共轭是盒 $\{\mathbf{y} : \|\mathbf{y}\|_\infty \le \lambda\}$ 的指示函数。证明该分解将软阈值化 :eqref:`eq_mdl-opt-soft-threshold` 写为 $\mathbf{z}$ 减去裁剪后的 $\mathbf{z}$。
    1. $\psi = \lambda\|\cdot\|_2$ 的共轭是半径为 $\lambda$ 的 $\ell_2$ 球的指示函数，其近端算子即到该球上的投影——也就是梯度裁剪中的按范数裁剪映射。利用该分解由裁剪公式恢复 group-lasso 练习中的分块软阈值化公式。当 $\mathbf{z} = (3, 4)$ 且 $\lambda = 1$ 时，本节中的哪两个向量之和恰好等于 $\mathbf{z}$？
   :exlabel:`ex_mdl-convexity-moreau-decomposition`

<!--en:78145982-->
1. [code] **加速近端梯度**。● FISTA :cite:`Beck.Teboulle.2009` 为 $F = s + \psi$ 的 ISTA 更新 :eqref:`eq_mdl-opt-ista` 加入了动量。令 $\mathbf{v}_1 = \mathbf{x}_0$、$t_1 = 1$，对 $k \ge 1$ 迭代

   $$\begin{aligned}\mathbf{x}_k &= \mathrm{prox}_{\eta \psi}\bigl(\mathbf{v}_k - \eta \nabla s(\mathbf{v}_k)\bigr), \\ t_{k+1} &= \tfrac12\Bigl(1 + \sqrt{1 + 4t_k^2}\Bigr), \\ \mathbf{v}_{k+1} &= \mathbf{x}_k + \frac{t_k - 1}{t_{k+1}}\,(\mathbf{x}_k - \mathbf{x}_{k-1}).\end{aligned}$$

   当 $\eta = 1/L$ 时，其目标间隙满足 $F(\mathbf{x}_k) - F^\star \le 2L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2/(k+1)^2$，优于 ISTA 的 $O(1/k)$。
    1. 参照投影的证明方式，将刻画 $\mathrm{prox}_{\eta\psi}(\mathbf{u})$ 与 $\mathrm{prox}_{\eta\psi}(\mathbf{v})$ 的两条次梯度不等式相加，证明近端算子具有非扩张性：$\|\mathrm{prox}_{\eta\psi}(\mathbf{u}) - \mathrm{prox}_{\eta\psi}(\mathbf{v})\| \le \|\mathbf{u} - \mathbf{v}\|$。
    1. 在同一 lasso 问题的 ISTA 代码单元中加入 FISTA，以 $10^4$ 步 ISTA 的结果作为 $F^\star$，在对数坐标轴上绘制两种方法在 100 步内的 $F(\mathbf{x}_k) - F^\star$。10 步之后哪种方法领先，30 步之后呢？结合 PGD 收缩命题与 (a) 解释 ISTA 的直线衰减。
    1. 沿 FISTA 迭代序列，$F(\mathbf{x}_k)$ 是否单调下降？
    1. 将 $\mathbf{A}$ 替换为 $30 \times 100$ 的高斯随机矩阵，预设相同的三个非零系数，并将两种方法各运行 1000 步。现在 FISTA 在哪个 $k$ 区间内领先？尽管 $\mathbf{A}^\top\mathbf{A}$ 是奇异的，为何 ISTA 最终仍会进入快速的线性收敛阶段？
   :exlabel:`ex_mdl-convexity-accelerated-proximal-gradient`

<!--en:6b68d4f6-->
[讨论](https://d2l.discourse.group/t/36831)

<!--en:27bad0b5-->
约束优化<br>**拉格朗日乘子 · KKT 条件 · 欧几里得与单纯形投影 · 近端算子与 ISTA · 坐标下降**

<!--en:3fc41ac8-->
::: {.slide title="当最优点的梯度不为零"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:97a948a1-->
将 $\mathbf{y} = (3, 4)$ 投影到单位圆盘 $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|_2^2 - 1) \le 0$，即最小化 $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|_2^2$：

<!--en:a15989bd-->
- **$\mathbf{x}^\star = (0.6, 0.8)$ 处梯度非零**：$\nabla f(\mathbf{x}^\star) = (-2.4, -3.2) \neq \mathbf{0}$。

<!--en:672eed55-->
- **力学平衡**：没有任何可行移动能降低 $f$，因为边界外法线 $\nabla g(\mathbf{x}^\star)$ 以乘子 $\lambda^\star = 4$ 反推回来。

<!--en:e9075685-->
::: {.slide title="等式约束与等值线相切"}

<!--en:b87e66e5-->
[拉格朗日乘子]{.kicker}

<!--en:e1612161-->
考虑在等式曲面 $h(\mathbf{x}) = 0$（如单位圆周 $h(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) = 0$）上最小化可微目标 $f(\mathbf{x})$：

<!--en:63c21f14-->
- **相交等值线绝非最优**：若 $f$ 的等值线穿过 $\{h = 0\}$，则 $\nabla f$ 沿曲面有非零切向分量，提供可行下降方向。

<!--en:76fdca57-->
- **相切条件**：在满足 $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$ 的任意局部极值点 $\mathbf{x}^\star$ 处，$f$ 的等值线与 $\{h = 0\}$ 相切，法向量平行：
  $$\nabla f(\mathbf{x}^\star) + \nu^\star\,\nabla h(\mathbf{x}^\star) = \mathbf{0}$$

<!--en:75a136d9-->
::: {.slide title="拉格朗日函数与圆周上的驻点"}

<!--en:b87e66e5-2-->
[拉格朗日乘子]{.kicker}

<!--en:6e363a63-->
将法向量平行与可行性 $h(\mathbf{x}) = 0$ 两项要求打包进关于 $(\mathbf{x}, \nu)$ 的单个函数——**拉格朗日函数**：

<!--en:942b48ff-->
- **求解单位圆周问题（$\mathbf{y} = (3, 4)$）**：
  1. 驻点条件 $\nabla_{\mathbf{x}}\mathcal{L} = (\mathbf{x} - \mathbf{y}) + \nu\mathbf{x} = \mathbf{0}$ 将 $\mathbf{x} = \frac{\mathbf{y}}{1 + \nu}$ 置于过 $\mathbf{y}$ 的射线上。
  2. 可行性 $\|\mathbf{x}\|_2 = 1$ 要求 $|1 + \nu| = \|\mathbf{y}\|_2 = 5$，给出两解：
     - **$\nu^\star = +4$**：$\mathbf{x}^\star = (0.6, 0.8)$，距 $\mathbf{y}$ 为 $4$（$f = 8$，**全局最小值**）。
     - **$\nu = -6$**：$\mathbf{x} = (-0.6, -0.8)$，距 $\mathbf{y}$ 为 $6$（$f = 18$，**全局最大值**）。

<!--en:5c616901-->
- **为何 $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$ 不可或缺**：在 $h(x_1, x_2) = x_1^2 + x_2^2 = 0$ 下求 $\min x_1$，唯一可行点 $\mathbf{0}$ 有 $\nabla f(\mathbf{0}) = (1, 0)$ 而 $\nabla h(\mathbf{0}) = \mathbf{0}$，不存在乘子 $\nu$。

<!--en:71a31778-->
::: {.slide title="超平面最近点与影子价格"}

<!--en:b87e66e5-3-->
[拉格朗日乘子]{.kicker}

<!--en:f3911b8f-->
在超平面 $h(\mathbf{x}) = \mathbf{a}^\top\mathbf{x} - b = 0$ 上最小化 $f(\mathbf{x}) = \tfrac12\|\mathbf{x}\|_2^2$，得 $\mathbf{x} = -\nu\mathbf{a}$ 以及：

<!--en:235ccc85-->
- **影子价格**：对阈值 $b$ 求 $p^\star(b)$ 的导数揭示 $\frac{\partial p^\star(b)}{\partial b} = -\nu^\star$。

<!--en:0b83bc9f-->
::: {.slide title="不等式约束：活跃边界与非活跃边界"}

<!--en:337be85b-->
[不等式约束]{.kicker}

<!--en:1a5c79be-->
在实心球 $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|_2^2 - r^2) \le 0$ 上最小化 $\tfrac12\|\mathbf{x} - \mathbf{y}\|_2^2$ 分为两种情形：

<!--en:2b5a606c-->
- **非活跃（$g(\mathbf{x}^\star) < 0$，$\|\mathbf{y}\| < r$）**：$\mathbf{x}^\star = \mathbf{y}$ 落在球内部且 $\lambda^\star = 0$。

<!--en:46fd58d2-->
- **活跃（$g(\mathbf{x}^\star) = 0$，$\|\mathbf{y}\| \ge r$）**：$\mathbf{x}^\star = r\mathbf{y}/\|\mathbf{y}\|$ 落在球面边界上且 $\lambda^\star \ge 0$。

<!--en:2ba6b73b-->
::: {.slide title="验证梯度裁剪中的力平衡"}

<!--en:337be85b-2-->
[不等式约束]{.kicker}

<!--en:4f206d35-->
对于 $\mathbf{y} = (3, 4)$ 和半径 $r = 1$，活跃约束公式给出 $\lambda^\star = 5/1 - 1 = 4$ 与 $\mathbf{x}^\star = (0.6, 0.8)$：

<!--en:a3f667c5-->
**为何不等式乘子必须非负（$\lambda^\star \ge 0$）**：由于 $\nabla g(\mathbf{x}^\star)$ 从可行集 $\{g \le 0\}$ 指向*外部*，带 $\lambda^\star \ge 0$ 的平稳性 $-\nabla f(\mathbf{x}^\star) = \lambda^\star \nabla g(\mathbf{x}^\star)$ 确保下降方向 $-\nabla f$ 向外拉向边界墙。若 $\lambda^\star < 0$，则 $-\nabla f$ 指向*内部*，步入内部即可降低 $f$。

<!--en:e2295582-->
::: {.slide title="四条 Karush–Kuhn–Tucker（KKT）条件"}

<!--en:03246263-->
[KKT 条件]{.kicker}

<!--en:5e79d6f2-->
对于 $\min_{\mathbf{x}} f(\mathbf{x})$，受约束于 $g_i(\mathbf{x}) \le 0$ 和 $h_j(\mathbf{x}) = 0$，构造 $\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu}) = f(\mathbf{x}) + \sum_i \lambda_i g_i(\mathbf{x}) + \sum_j \nu_j h_j(\mathbf{x})$：

<!--en:b2d6f59f-->
- **可行性**：原始可行性（$g_i(\mathbf{x}^\star) \le 0, h_j(\mathbf{x}^\star) = 0$）与对偶可行性（$\lambda_i^\star \ge 0$）。

<!--en:93edc294-->
- **互补松弛性**：对每个 $i$ 有 $\lambda_i^\star g_i(\mathbf{x}^\star) = 0$（非活跃边界墙不施力）。

<!--en:88c8e0a1-->
::: {.slide title="活跃约束的法锥几何"}

<!--en:03246263-2-->
[KKT 条件]{.kicker}

<!--en:6148fd1d-->
由互补松弛性，非活跃约束（$g_i(\mathbf{x}^\star) < 0$）满足 $\lambda_i^\star = 0$ 并从平稳性求和中消失。令 $\mathcal{A}(\mathbf{x}^\star) = \{i : g_i(\mathbf{x}^\star) = 0\}$ 表示活跃集，且 $\lambda_i^\star \ge 0$：

<!--en:de7c92a7-->
- **法锥**：在最优点处，最速下降方向 $-\nabla f(\mathbf{x}^\star)$ 必须位于各活跃边界外法向量 $\nabla g_i(\mathbf{x}^\star)$ 张成的凸锥内。

<!--en:0f8b3ad5-->
- **非凸警示**：对于 $\min_{x \in [-1, 1]} -x^2$，内点 $x = 0$ 配合 $\lambda_1 = \lambda_2 = 0$ 满足全部四条 KKT 条件，但 $x = 0$ 却是全局*极大值*。

<!--en:00a52566-->
::: {.slide title="约束规范：LICQ 与 Slater 条件"}

<!--en:449fc0b5-->
[KKT 必要性与充分性]{.kicker}

<!--en:561d1d6d-->
两条正则性条件保证每个局部极小值都是 KKT 点（排除约束梯度退化的边界尖点）：

<!--en:5ab442db-->
- **1. 线性无关约束规范（LICQ——一般光滑问题）**：
  在 $\mathbf{x}^\star$ 处所有活跃不等式约束与所有等式约束的梯度
  $$\big\{\nabla g_i(\mathbf{x}^\star) : i \in \mathcal{A}(\mathbf{x}^\star)\big\} \cup \big\{\nabla h_j(\mathbf{x}^\star) : j = 1, \ldots, p\big\},$$
  线性无关。

<!--en:3174f87d-->
- **2. Slater 条件（凸问题——$f, g_i$ 凸，$h_j$ 仿射）**：
  存在单个严格可行点 $\bar{\mathbf{x}}$ 满足：
  $$g_i(\bar{\mathbf{x}}) < 0 \;\text{ (for all non-affine } g_i\text{)}, \qquad g_i(\bar{\mathbf{x}}) \le 0 \;\text{ (for affine } g_i\text{)}, \qquad h_j(\bar{\mathbf{x}}) = 0 \;\forall\,j$$
  验证 Slater 条件只需找到一个内点（例如对任意半径 $r > 0$ 的范数球取 $\bar{\mathbf{x}} = \mathbf{0}$），无须事先知道 $\mathbf{x}^\star$。

<!--en:6d26d651-->
::: {.slide title="证明凸性下的 KKT 充分性"}

<!--en:449fc0b5-2-->
[KKT 必要性与充分性]{.kicker}

<!--en:71287f67-->
对于凸问题（$f$ 和 $g_i$ 凸且可微，$h_j$ 仿射），KKT 条件**始终充分**以保证全局最优性，完全不需要约束规范：

<!--en:048fea72-->
- **命题**：若 $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 满足凸问题的 KKT 条件，则对任意可行 $\mathbf{x}$ 有 $f(\mathbf{x}^\star) \le f(\mathbf{x})$。

<!--en:ea213e18-->
- **三行证明**：
  1. 固定 KKT 乘子并考虑 $\varphi(\mathbf{x}) = \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star) = f(\mathbf{x}) + \sum_i \lambda_i^\star g_i(\mathbf{x}) + \sum_j \nu_j^\star h_j(\mathbf{x})$。由于 $\lambda_i^\star \ge 0$，$\varphi(\mathbf{x})$ 是凸函数的非负加权和加上仿射函数，因此 $\varphi$ 在 $\mathbb{R}^n$ 上是凸函数。
  2. 由 KKT 平稳性有 $\nabla\varphi(\mathbf{x}^\star) = \mathbf{0}$，因此 $\mathbf{x}^\star$ 是 $\varphi$ 的无约束全局极小值点：对所有 $\mathbf{x} \in \mathbb{R}^n$ 有 $\varphi(\mathbf{x}) \ge \varphi(\mathbf{x}^\star)$。
  3. 对任意可行 $\mathbf{x}$（$g_i(\mathbf{x}) \le 0, h_j(\mathbf{x}) = 0$），由互补松弛性（$\lambda_i^\star g_i(\mathbf{x}^\star) = 0$）得：
     $$f(\mathbf{x}) \ge f(\mathbf{x}) + \sum_{i=1}^m \lambda_i^\star g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j^\star h_j(\mathbf{x}) = \varphi(\mathbf{x}) \ge \varphi(\mathbf{x}^\star) = f(\mathbf{x}^\star)$$

<!--en:c81b9aec-->
::: {.slide title="闭凸集上的欧氏投影"}

<!--en:ffb1cc92-->
[投影]{.kicker}

<!--en:db2b6ee0-->
对于任意非空闭凸集 $C \subseteq \mathbb{R}^n$，**欧氏投影** $\Pi_C(\mathbf{y})$ 将 $\mathbf{y} \in \mathbb{R}^n$ 映射到 $C$ 中唯一的最近点：

<!--en:874ec675-->
- **存在性与唯一性**：将 $C$ 与以 $\mathbf{y}$ 为中心的闭球求交得到紧集（连续性保证存在性），而 $\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ 的 $1$-强凸性保证唯一性。

<!--en:f497f485-->
- **基本投影的闭式字典**：
  - *欧氏球 $\{ \|\mathbf{x}\|_2 \le r \}$*：$\Pi_C(\mathbf{y}) = \frac{\mathbf{y}}{\max(1,\, \|\mathbf{y}\|_2 / r)}$。
  - *轴对齐盒 $[a_i, b_i]$*：$\Pi_C(\mathbf{y})_i = \min\big(b_i, \max(a_i, y_i)\big)$（逐坐标裁剪）。
  - *半空间 $\{ \mathbf{a}^\top\mathbf{x} \ge b \}$*：$\Pi_C(\mathbf{y}) = \mathbf{y} + \frac{\max(0,\, b - \mathbf{a}^\top\mathbf{y})}{\|\mathbf{a}\|_2^2}\,\mathbf{a}$。

<!--en:ba489448-->
::: {.slide title="钝角变分不等式"}

<!--en:ffb1cc92-2-->
[投影]{.kicker}

<!--en:9c649b53-->
点 $\hat{\mathbf{x}} \in C$ 是投影 $\Pi_C(\mathbf{y})$，当且仅当残差向量 $\mathbf{y} - \hat{\mathbf{x}}$ 与指向 $C$ 内的每条可行弦 $\mathbf{x} - \hat{\mathbf{x}}$ 均成钝角（或直角），即夹角 $\ge 90^\circ$（$\forall\,\mathbf{x} \in C$）：

<!--en:48925e4e-->
- **必要性**：沿 $(1-\theta)\hat{\mathbf{x}} + \theta\mathbf{x} \in C$ 移动不能降低 $\varphi(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$，因此 $\nabla\varphi(\hat{\mathbf{x}})^\top(\mathbf{x} - \hat{\mathbf{x}}) = (\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}}) \ge 0$。

<!--en:5a320c57-->
- **充分性**：由凸函数 $\varphi$ 的切线界得 $\varphi(\mathbf{x}) \ge \varphi(\hat{\mathbf{x}}) + (\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}}) \ge \varphi(\hat{\mathbf{x}})$。

<!--en:19d25f80-->
::: {.slide title="证明投影具有非扩张性"}

<!--en:ffb1cc92-3-->
[投影]{.kicker}

<!--en:eafd7bae-->
将两点投影到闭凸集 $C$ 上绝不会增大它们之间的欧氏距离：

<!--en:ba347460-->
- **三行证明**：将两条钝角不等式 $(\mathbf{x} - \mathbf{u})^\top(\mathbf{v} - \mathbf{u}) \le 0$ 和 $(\mathbf{y} - \mathbf{v})^\top(\mathbf{u} - \mathbf{v}) \le 0$（其中 $\mathbf{u} = \Pi_C(\mathbf{x}), \mathbf{v} = \Pi_C(\mathbf{y})$）相加，得到 $\|\mathbf{u} - \mathbf{v}\|_2^2 \le (\mathbf{x} - \mathbf{y})^\top(\mathbf{u} - \mathbf{v})$，再应用 Cauchy–Schwarz 不等式即可。

<!--en:f7328b02-->
::: {.slide title="投影梯度下降与不动点"}

<!--en:a5da397f-->
[投影梯度下降]{.kicker}

<!--en:9457b46a-->
**投影梯度下降（PGD）**交替执行梯度步与到 $C$ 上的欧氏投影：

<!--en:aadb6a96-->
- **不动点凭证**：$\mathbf{x}^\star = \Pi_C(\mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star))$ 当且仅当对所有 $\mathbf{x} \in C$ 有 $\nabla f(\mathbf{x}^\star)^\top(\mathbf{x} - \mathbf{x}^\star) \ge 0$（不存在可行下降方向；当 $f$ 凸时即为全局最优）。

<!--en:618d29f5-->
::: {.slide title="为何 PGD 的收缩速度不亚于无约束 GD"}

<!--en:a5da397f-2-->
[投影梯度下降]{.kicker}

<!--en:407b2fae-->
在每次梯度更新后添加投影步骤会拖慢收敛吗？在 $\mu$-强凸、$L$-光滑函数（$\mu\mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L\mathbf{I}$）上，非扩张性保证了与无约束梯度下降*完全相同*的最坏情况收缩因子 $\rho = \max(|1 - \eta\mu|, |1 - \eta L|)$：

<!--en:8502c261-->
- **第 1 步：将 $\mathbf{x}^\star$ 写作不动点**：$\mathbf{x}^\star = \Pi_C\big(\mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star)\big)$。

<!--en:4e5e3f43-->
- **第 2 步：利用非扩张性消去 $\Pi_C$**：
  $$\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| = \big\|\Pi_C(\mathbf{x}_k - \eta\nabla f(\mathbf{x}_k)) - \Pi_C(\mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star))\big\| \le \big\|(\mathbf{x}_k - \mathbf{x}^\star) - \eta\big(\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star)\big)\big\|$$

<!--en:52b8d0d8-->
- **第 3 步：应用微积分基本定理**：令 $\bar{\mathbf{H}} = \int_0^1 \nabla^2 f(\mathbf{x}^\star + t(\mathbf{x}_k - \mathbf{x}^\star))\,dt$（$\mu\mathbf{I} \preceq \bar{\mathbf{H}} \preceq L\mathbf{I}$），则
  $$\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| \le \big\|(\mathbf{I} - \eta\bar{\mathbf{H}})(\mathbf{x}_k - \mathbf{x}^\star)\big\| \le \max\big(|1 - \eta\mu|,\, |1 - \eta L|\big)\,\|\mathbf{x}_k - \mathbf{x}^\star\|$$

<!--en:09fb2a26-->
::: {.slide title="κ = 1000 狭谷上的两阶段 PGD 动力学"}

<!--en:a5da397f-3-->
[投影梯度下降]{.kicker}

<!--en:f3d08a2a-->
使用步长 $\eta = 1.5 \times 10^{-3}$ 的 PGD 从 $(3, 4)$ 出发，在半空间 $x_1 + x_2 \ge 1$ 上最小化 $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$（$\mathbf{x}^\star = (\frac{1000}{1001}, \frac{1}{1001})$，$\lambda^\star = \frac{1000}{1001}$）：

<!--en:b2b5a5ad-->
- **为何是 $738$ 步而非 $10{,}200$ 步？** 在首步投影之后，迭代点一直在内部以较慢的速率 $1 - \eta = 0.9985$ 漂移至第 $732$ 步。一旦在第 $733$ 步撞上边界直线 $x_1 + x_2 = 1$，限制在该直线上的二次函数曲率为 $500.5$，每步按 $1 - 500.5\eta = 0.249$ 迅速收缩。

<!--en:8745beec-->
::: {.slide title="向概率单纯形投影（Sparsemax）"}

<!--en:8ffaa442-->
[单纯形投影]{.kicker}

<!--en:80f6d60d-->
要将分数向量 $\mathbf{y} \in \mathbb{R}^n$ 投影到概率单纯形 $\Delta = \{\mathbf{x} \succeq \mathbf{0} : \mathbf{1}^\top\mathbf{x} = 1\}$，需求解 $\min_{\mathbf{x} \in \Delta}\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$：

<!--en:538d112d-->
- **KKT 平稳性与松弛性**：为 $\sum_i x_i = 1$ 引入乘子 $\tau$，为 $-x_i \le 0$ 引入乘子 $\lambda_i \ge 0$，平稳性 $x_i - y_i + \tau - \lambda_i = 0$ 与 $\lambda_i x_i = 0$ 归结为 $x_i^\star = \max(y_i - \tau,\, 0)$，其中 $\tau$ 由单位和预算唯一确定：
  $$\sum_{i=1}^n \max(y_i - \tau,\, 0) = 1$$

<!--en:b39abe67-->
- **精确的 $O(n\log n)$ 排序–阈值算法**：排序得 $u_1 \ge \cdots \ge u_n$，计算 $\tau_k = \frac{1}{k}\big(\sum_{j=1}^k u_j - 1\big)$，并选取满足 $u_k > \tau_k$ 的最大 $k$。

<!--en:b3b793df-->
::: {.slide title="通过顶点检验认证单纯形投影"}

<!--en:8ffaa442-2-->
[单纯形投影]{.kicker}

<!--en:9338f552-->
由于 $x_i(\tau) = \max(y_i - \tau, 0)$ 与 $\lambda_i(\tau) = \max(0, \tau - y_i)$ 对*任意*标量 $\tau$ 都满足平稳性、对偶可行性与互补松弛性，仅检查这三条 KKT 残差会被错误的 $\tau$ 欺骗：

<!--en:a3bd6bd8-->
- 只有单位和预算 $\sum_i x_i = 1$ 以及在 $n$ 个单纯形顶点 $\mathbf{e}_i$ 上检验的钝角凭证 $\max_{1 \le i \le n}(\mathbf{y} - \mathbf{x}^\star)^\top(\mathbf{e}_i - \mathbf{x}^\star) \le 0$，才能认证 $\mathbf{x}^\star = \Pi_\Delta(\mathbf{y})$。

<!--en:a7174e79-->
::: {.slide title="为何次梯度下降无法产生稀疏性"}

<!--en:f48e9910-->
[近端算子]{.kicker}

<!--en:b9c976c0-->
**lasso** 最小化 $F(\mathbf{w}) = \tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|_2^2 + \lambda\|\mathbf{w}\|_1$（$\mathbf{A} \in \mathbb{R}^{100 \times 8}$，预设 $5$ 个零权重，$\lambda = 3$）。若以 $\eta = 1/L$ 运行次梯度下降 $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\big(\mathbf{A}^\top(\mathbf{A}\mathbf{w}_k - \mathbf{b}) + \lambda\,\mathrm{sign}(\mathbf{w}_k)\big)$，会发生什么？

<!--en:a33a045c-->
**为何次梯度步会在零点附近来回抖动**：在预设为零的坐标上，光滑梯度幅值 $< \lambda$，因此次梯度推力 $\pm\eta\lambda$ 占据主导并几乎每步翻转该坐标符号，最终留下 $0$ 个精确的零。

<!--en:f53f0da1-->
::: {.slide title="软阈值化与近端算子"}

<!--en:f48e9910-2-->
[近端算子]{.kicker}

<!--en:d30e774d-->
**近端算子**在最小化非光滑凸惩罚 $\psi(\mathbf{x})$ 与通过二次项锚定在 $\mathbf{z}$ 附近之间取得平衡：

<!--en:ea1bbf69-->
- **一维软阈值化（$\psi(x) = \lambda|x|$）**：由 Fermat 法则 $0 \in \lambda\partial|x| + (x - z)$ 得 $\mathrm{prox}_{\lambda|\cdot|}(z) = \mathrm{sign}(z)\max(|z| - \lambda, 0)$，在 $|z| \le \lambda$ 上具有精确置零的**死区**。

<!--en:e65d17ab-->
::: {.slide title="近端梯度下降（ISTA）恢复精确零点"}

<!--en:f48e9910-3-->
[近端算子]{.kicker}

<!--en:e94d170e-->
对于复合目标 $F(\mathbf{w}) = s(\mathbf{w}) + \psi(\mathbf{w})$（$s$ 凸且 $L$-光滑，$\psi$ 恰当闭凸），**近端梯度下降**最小化 $s$ 的 $L$-光滑二次上界与*精确*惩罚 $\psi$ 之和：

<!--en:1e49517a-->
- 当 $\psi(\mathbf{w}) = \lambda\|\mathbf{w}\|_1$ 时，该更新即 **ISTA**（迭代收缩阈值算法）：其死区 $[-\eta\lambda, \eta\lambda]$ 恰好吸收了次梯度下降的抖动幅度，干净地恢复全部 $5$ 个预设零点。

<!--en:32fc2098-->
::: {.slide title="lasso 上的循环坐标下降"}

<!--en:07d2c9a4-->
[坐标下降]{.kicker}

<!--en:81f2c977-->
由于 $\|\mathbf{w}\|_1 = \sum_{j=1}^d |w_j|$ 在坐标间可分，沿单个权重 $w_j$ 最小化 lasso（部分残差 $\mathbf{r}_{-j} = \mathbf{b} - \sum_{i \neq j}\mathbf{a}_i w_i$，相关性 $c_j = \mathbf{a}_j^\top\mathbf{r}_{-j}$）具有精确闭式解：

<!--en:a4b62c49-->
- **为何坐标扫描胜过 ISTA**：每次坐标步使用各自的单列曲率 $L_j = \|\mathbf{a}_j\|_2^2 \approx 100$，而非全局特征值上限 $L = \lambda_{\max}(\mathbf{A}^\top\mathbf{A}) \approx 160$，仅需 $4$–$6$ 轮即可达到 $10^{-8}$，而 ISTA 需 $12$–$25$ 步。

<!--en:6e44ef82-->
::: {.slide title="概念检验：KKT、单纯形投影与近端算子"}

<!--en:26a317d8-->
[检验理解]{.kicker}

<!--en:e713842f-->
运用 KKT 与近端法则完成以下三道计算：

<!--en:1b806048-->
1. 将 $\mathbf{y}_1 = (1.5, 2.0)$ 和 $\mathbf{y}_2 = (0.3, 0.4)$ 投影到单位圆盘 $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|_2^2 - 1) \le 0$ 上。两者各自的最优点 $\mathbf{x}^\star$ 与 KKT 乘子 $\lambda^\star$ 是什么？

<!--en:9426e669-->
2. 将分数向量 $\mathbf{y} = (0.9, 0.5, -0.2)$ 投影到概率单纯形 $\Delta$ 上：哪些坐标存活（$k$），阈值 $\tau$ 是多少，$\Pi_\Delta(\mathbf{y})$ 是什么？

<!--en:66611403-->
3. 计算 $\lambda = 0.7$ 时软阈值化算子 $\mathrm{prox}_{\lambda|\cdot|}(z)$ 在 $z = 0.5$ 和 $z = -2.0$ 处的取值。

<!--en:59d4060d-->
**解答**：**(1)** $\|\mathbf{y}_1\|_2 = 2.5 > 1$（活跃）：$\lambda^\star = 2.5 - 1 = \mathbf{1.5}$ 且 $\mathbf{x}^\star = \mathbf{y}_1 / 2.5 = \mathbf{(0.6, 0.8)}$。$\|\mathbf{y}_2\|_2 = 0.5 < 1$（非活跃）：$\lambda^\star = \mathbf{0}$ 且 $\mathbf{x}^\star = \mathbf{(0.3, 0.4)}$。**(2)** 候选阈值 $\tau_k = (\sum_{j \le k} y_j - 1)/k$：$\tau_1 = -0.1 < 0.9$（有效），$\tau_2 = (1.4 - 1)/2 = 0.2 < 0.5$（有效），$\tau_3 = 0.2/3 \approx 0.067 \not< -0.2$（无效）。故 $k = 2$，$\tau = \mathbf{0.2}$，$\Pi_\Delta(\mathbf{y}) = \mathbf{(0.7, 0.3, 0.0)}$。**(3)** 在 $z = 0.5$ 处，$|0.5| \le 0.7$ 落入死区，因此 $\mathrm{prox}_{0.7|\cdot|}(0.5) = \mathbf{0}$。在 $z = -2.0$ 处，$\mathrm{prox}_{0.7|\cdot|}(-2.0) = -(2.0 - 0.7) = \mathbf{-1.3}$。

<!--en:c6788622-->
::: {.slide title="小结：约束优化与算子"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:fc612d2e-->
| 问题 / 方法 | 数学条件 / 更新 | 最优性 / 速率保证 | 深度学习与机器学习角色 |

<!--en:f2b24e1f-->
| **等式拉格朗日** | $\nabla f(\mathbf{x}^\star) + \sum_j \nu_j^\star \nabla h_j(\mathbf{x}^\star) = \mathbf{0}$，$h_j = 0$ | LICQ 下必要；$\nu_j^\star = -\partial p^\star/\partial b_j$ | 超平面投影、归一化约束 |

<!--en:5747d380-->
| **不等式 KKT** | 平稳性、原始 / 对偶可行性（$\lambda_i^\star \ge 0$）、$\lambda_i^\star g_i(\mathbf{x}^\star) = 0$ | 凸问题充分；Slater 条件下必要 | 梯度裁剪、SVM、范数预算正则化 |

<!--en:82ba748b-->
| **欧氏投影 $\Pi_C$** | $(\mathbf{y} - \Pi_C(\mathbf{y}))^\top(\mathbf{x} - \Pi_C(\mathbf{y})) \le 0\;\forall\mathbf{x}\in C$ | 唯一且非扩张（$\|\Pi_C(\mathbf{x}) - \Pi_C(\mathbf{y})\| \le \|\mathbf{x}-\mathbf{y}\|$） | PGD $\mathbf{x}_{k+1} = \Pi_C(\mathbf{x}_k - \eta\nabla f(\mathbf{x}_k))$ 至少与 GD 同速收缩（相同 $\rho$） |

<!--en:950ef665-->
| **单纯形投影** | $x_i^\star = \max(y_i - \tau, 0)$ 且 $\sum_i x_i^\star = 1$ | 精确的 $O(n\log n)$ 排序–阈值算法 | 具有精确零元素的 `sparsemax` 注意力权重 |

<!--en:4db68f42-->
| **近端梯度（ISTA）** | $\mathbf{w}_{k+1} = \mathrm{prox}_{\eta\psi}(\mathbf{w}_k - \eta\nabla s(\mathbf{w}_k))$ | 凸 $O(1/k)$，强凸线性 $(1-\mu/L)^k$ | 软阈值化 $\mathrm{prox}_{\lambda\|\cdot\|_1}$ 产生精确权重稀疏性 |
