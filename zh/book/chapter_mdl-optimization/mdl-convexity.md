<!--en:75c07670-->
# 凸性

<!--en:ff8ee6bf-->
当一次训练结束时，我们对停驻点通常只知道一件事：损失在那里不再下降。采用安全步长的梯度下降能够可靠地到达梯度几乎为零的驻点（:numref:`sec_mdl-gradient-based-optimization`），牛顿法到达得更快，哪怕那个驻点其实是一个鞍点（:numref:`sec_mdl-curvature-methods`）。然而这两种保证都无法告诉我们，别处是否还藏着好得多的解。本节探讨驻点何时真正是最优解，以及梯度下降能以多快速度收敛到那里。

<!--en:3c25e1d1-->
一个简单的一维实验足以说明这绝非空谈。假设我们从 $500$ 个随机起点出发，运行完全相同的梯度下降循环，先作用于碗函数 $f(x) = (x - \tfrac12)^2$，再作用于倾斜双阱函数 $\phi(x) = (x^2 - 1)^2 + x/2$。在碗函数上，每一次运行都落到同一个最小值点；而在双阱函数上，近半数运行被困在较浅的谷底，其损失比全局最小值高出将近整整一个单位。那些被困的运行同样具有零梯度——这正是驻点保证所能承诺的全部——仅凭梯度本身看不出附近还藏着更深的谷底。

<!--en:2e54a59c-->
这两个函数的差异归根结底在于单一的几何性质：碗函数图像上任意两点之间的弦都位于图像上方，而双阱函数存在切入曲线下方的弦。弦始终位于图像上方或与之重合的函数称为*凸函数*，对于它们，开篇问题有着最简洁的答案：每个局部最小值都是全局最小值，证明只需三行（:numref:`subsec_mdl-local-global`）。支撑这一结论的是一个更为有用的事实：凸函数的任意切线都在整个定义域上位于图像下方，因此单点的局部信息就能全局约束整个函数。沿梯度下降的迭代点累加这一切线下界，即可得到对任意起点都成立的收敛速率；对随机变量取期望，则得到概率论与信息论章的主力工具——Jensen 不等式。

<!--en:7a9de611-->
本节涵盖内容较广，但并非每条结论都分量相同。有三个核心思想最值得铭记于心：切线下界、局部最小值即全局最小值，以及梯度下降的线性收敛速率——其证明仅依赖一条即便凸性失效时仍能存活的不等式。我们先介绍凸集与凸函数的三种等价判定，再推导其主要推论并整理一套识别凸损失的简明法则。既然深度网络的损失并非凸函数，本节最后将追问这套理论中哪些部分仍能延续到深度网络。如果时间紧迫，你可以阅读 :numref:`subsec_mdl-three-lenses` 中的弦条件与切线条件，然后直接跳至 :numref:`subsec_mdl-why-convexity-matters`。贯穿本节将有两个常客：用于检验收敛速率的主线二次函数 $\tfrac12(x_1^2 + 1000\,x_2^2)$，以及在所有凸性检验中全军覆没的双阱函数 $\phi$。

<!--en:3896d366-->
## 凸集

<!--en:b850c450-->
由于凸函数是沿定义域中两点间的线段定义的，我们首先考察这些点所在的集合。损失函数的定义域、约束问题的可行域以及全体最小值点的集合全都是集合。好在我们只需一套小巧的工具箱：一条定义、三类标准示例，以及一条从已有凸集构造新凸集的规则。

<!--en:21ba3fb9-->
### 定义与示例

<!--en:89f8bc2d-->
从几何上看，如果连接集合内任意两点的直线段完全留在集合内部，则称该集合是凸的。形式化地，称 $d$ 维点集 $C \subseteq \mathbb{R}^d$ 为**凸集**，如果

<!--en:274230d2-->
当 $\theta$ 从 $1$ 变到 $0$ 时，组合 $\theta\mathbf{x} + (1-\theta)\mathbf{y}$ 扫过从 $\mathbf{x}$ 到 $\mathbf{y}$ 的线段。:numref:`fig_mdl-opt-convex-vs-nonconvex-set` 对比了凸集与非凸的新月形，并展示了深度学习中最常出现的两个凸集：概率单纯形与半空间。

<!--en:eb0bdfd1-->
![凸集与非凸集。左：凸集，任意两点间的线段都留在集合内。中：非凸新月形，其中两点的连弦穿出集合外部。右：概率单纯形 $\{\mathbf{p}\succeq0,\ \mathbf{1}^\top\mathbf{p}=1\}$ 与半空间 $\{\mathbf{x}:\mathbf{a}^\top\mathbf{x}\leq b\}$，两者均为凸集。](../img/mdl-opt-convex-vs-nonconvex-set.svg)

<!--en:f2f3f9c0-->
为了看清该定义排除了什么，考虑圆环 $\{\mathbf{x} : 1 \le \|\mathbf{x}\| \le 2\}$。它同时包含 $(\tfrac32, 0)$ 与 $(-\tfrac32, 0)$，但两者的中点是原点，恰好落在空洞里。只要缺失一个中点，就足以违反 :eqref:`eq_mdl-opt-convex-set`。

<!--en:4fa3d563-->
三类凸集几乎囊括了本章遇到的所有集合。第一，任意超平面 $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} = b\}$ 与任意半空间 $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} \le b\}$ 都是凸集，因为 $\mathbf{a}^\top\mathbf{x}$ 是线性的：两个等于 $b$（或不超过 $b$）的数的加权平均仍然等于 $b$（或不超过 $b$）。第二，任意范数球 $\{\mathbf{x} : \|\mathbf{x}\| \le r\}$ 均由三角不等式与齐次性保证为凸集：$\|\theta\mathbf{x} + (1-\theta)\mathbf{y}\| \le \theta\|\mathbf{x}\| + (1-\theta)\|\mathbf{y}\| \le r$。这一条检验同时涵盖了权重衰减与梯度裁剪中的 $\ell_2$ 球，以及诱导稀疏正则化的 $\ell_1$ 球。第三是概率单纯形 $\Delta = \{\mathbf{p} \in \mathbb{R}^d : \mathbf{p} \succeq 0,\ \mathbf{1}^\top\mathbf{p} = 1\}$，其中 $\mathbf{p} \succeq 0$ 表示每个分量非负。注意力权重、类别概率与混合权重全都落在 $\Delta$ 上，而它的凸性直接由下一条规则得出。

<!--en:3df53121-->
### 由旧凸集构造新凸集

<!--en:e068cc9e-->
任意一族（有限或无限个）凸集的交集必然是凸集。若两点同在交集中，则它们属于该族中的每一个集合，因而两点间的线段留在每个集合内，进而留在交集内。直观来说，凸集没有凹陷，用无凹陷的集合去切割另一个无凹陷的集合不会切出凹陷。相反，并集没有这种保证：$[0,1] \cup [2,3]$ 是两个凸区间的并，但从 $1$ 到 $2$ 的线段离开了该集合。

<!--en:f6a475ab-->
仅凭交集保凸这一条规则，就能同时认证两个核心集合。概率单纯形是一个超平面（$\mathbf{1}^\top\mathbf{p} = 1$）与 $d$ 个半空间（$-p_i \le 0$）的交集，因此是凸集。同理，对称半正定（PSD）矩阵的集合是凸集，因为它是无穷多个半空间的交集：对每个固定向量 $\mathbf{z}$，约束 $\mathbf{z}^\top \mathbf{A} \mathbf{z} \ge 0$ 都是关于 $\mathbf{A}$ 的元素的单条线性不等式。

<!--en:44646dcb-->
我们也可以从内向外构造凸集。集合 $S$ 的**凸包**是点 $\mathbf{x}_i \in S$ 的所有加权平均 $\sum_i \theta_i \mathbf{x}_i$（$\theta_i \ge 0$ 且 $\sum_i \theta_i = 1$）组成的集合。它是凸集，而且事实上是包含 $S$ 的最小凸集（练习 :exref:`ex_mdl-convexity-prove-jensen-s-finite`）。从这个视角看，概率单纯形就是标准基向量 $\mathbf{e}_1, \ldots, \mathbf{e}_d$ 的凸包：每个概率分布都是若干确定事件的加权平均。

<!--en:533dffd2-->
## 凸函数

<!--en:f9e4bff9-->
正如凸集没有凹陷，凸函数的图像始终向上弯曲，从不跌入第二个山谷。下面我们建立凸性的三种等价判定——分别需要零阶、一阶和二阶导数——随后介绍两项精炼：支配梯度下降收敛速度的强凸性，以及处理带尖角损失函数的次梯度。如果三种判定中你只记一种，不妨记住第二种：切线下界几乎是本节所有证明的发动机。

<!--en:8ef3421c-->
### 弦条件

<!--en:e91f5187-->
第一种判定完全不需要导数，因此对绝对值函数与合页损失同样轻松适用。称凸定义域 $C$ 上的函数 $f : C \to \mathbb{R}$ 为**凸函数**，如果其图像始终位于连接图像上任意两点的弦的下方或与之重合：

<!--en:9857a3e8-->
此处左端在 $\mathbf{x}$ 与 $\mathbf{y}$ 之间的线段上求 $f$ 的值，右端则给出连接 $(\mathbf{x}, f(\mathbf{x}))$ 与 $(\mathbf{y}, f(\mathbf{y}))$ 的直弦在同一位置上方的高度。检验一个具体例子：对 $f(x) = x^2$，取 $x = 0$、$y = 2$、$\theta = \tfrac12$，图像位于 $f(1) = 1$，而弦位于 $\tfrac12 \cdot 0 + \tfrac12 \cdot 4 = 2$，确实满足 $1 \le 2$。对任意 $x$、$y$ 和 $\theta$，展开平方可见弦与图像之间的高度差为

<!--en:6fdc76d6-->
可见 $x^2$ 是凸函数，且弦高出图像的间隙随两点间距平方增长。稍后我们将在 Jensen 不等式中再次遇见这个完全相同的表达式——它正是方差。

<!--en:ba992571-->
顺便命名两个相近概念：只要 $\mathbf{x} \neq \mathbf{y}$ 且 $\theta \in (0, 1)$ 时不等式（:eqref:`eq_mdl-opt-chord`）严格成立，就称 $f$ 为**严格凸**函数；若 $-f$ 是凸函数，则称 $f$ 为**凹函数**。注意线性函数 $f(x) = x$ 既是凸函数也是凹函数，但并非严格凸函数，因为它的每条弦都直接贴在图像上。同时也要留意为何定义域 $C$ 必须是凸集：少了这一要求，中间点 $\theta\mathbf{x} + (1-\theta)\mathbf{y}$ 甚至可能根本不在 $f$ 的定义域内。

<!--en:6cff0c2c-->
凸函数与凸集是一枚几何硬币的两面。$f$ 的**上方图**是其图像及图像之上的区域 $\{(\mathbf{x}, t) : t \ge f(\mathbf{x})\}$。函数 $f$ 是凸函数当且仅当其上方图是凸集，因为上方图内两点的连弦留在图像上方恰好等价于 :eqref:`eq_mdl-opt-chord` 成立。凸性还通过**下水平集** $\{\mathbf{x} \in C : f(\mathbf{x}) \le c\}$ 从函数传递到集合：若 $f(\mathbf{x}) \le c$ 且 $f(\mathbf{y}) \le c$，弦不等式立即给出 $f(\theta\mathbf{x} + (1-\theta)\mathbf{y}) \le \theta c + (1-\theta) c = c$。正因如此，任何含凸函数 $g$ 的不等式约束 $g(\mathbf{x}) \le 0$ 都会自动刻画出凸的可行域。:numref:`fig_mdl-opt-epigraph-sublevel`(a) 展示了抛物线的这两个集合。

<!--en:51ced664-->
![上方图与下水平集。(a) 凸函数 $f(x) = \tfrac12 x^2 + \tfrac14$ 的上方图（阴影区域，向上无界延伸）是凸集，因此其中任意两点的连弦均留在内部。在高度 $c$ 处截断上方图并投影到 $x$ 轴即得下水平集 $\{f \le c\}$。(b) $f(x) = \sqrt{|x|}$ 的每个下水平集都是区间，但其上方图并非凸集：弦的中点落在图像下方。](../img/mdl-opt-epigraph-sublevel.svg)

<!--en:cfa27d6b-->
不过要小心：逆命题不成立。$f(x) = \sqrt{|x|}$ 的每个下水平集都是凸区间 $\{|x| \le c^2\}$，但 $f$ 本身并非凸函数。取 $x = 0$、$y = 1$、$\theta = \tfrac12$，图像高度为 $\sqrt{1/2} \approx 0.71$，而弦反而落在其下方的 $0.5$ 处（:numref:`fig_mdl-opt-epigraph-sublevel`(b)）。

<!--en:2a5e20d5-->
### 局部最小值即全局最小值

<!--en:11cd2ece-->
令人称奇的是，单靠弦条件就足以回答开篇提出的问题。:numref:`fig_mdl-opt-local-equals-global` 对比了两种地形：凸目标的单一吸引盆，与双阱函数的两个竞争吸引盆。

<!--en:4d0516ac-->
![(a) 在凸目标上，小固定步长的梯度下降从任意起点都能抵达全局最小值。(b) 在双阱函数上，相同的更新从不同起点出发会落入不同最小值；两个吸引盆在局部最大值处分界。](../img/mdl-opt-local-equals-global.svg)

<!--en:14171149-->
**命题**（局部最小值即全局最小值）。*若 $f$ 在凸集 $C$ 上是凸函数，则 $f$ 在 $C$ 上的每个局部最小值点都是全局最小值点。*

<!--en:14a5c097-->
**证明**。设 $\mathbf{x}^\star$ 为局部最小值点，$\mathbf{y} \in C$ 为任意其他点。对充分小的 $\theta > 0$，连向 $\mathbf{y}$ 的线段上的点 $\mathbf{z}_\theta = (1-\theta)\mathbf{x}^\star + \theta\mathbf{y}$ 落在 $\mathbf{x}^\star$ 局部最优的邻域内。结合局部最优性与弦不等式，得

<!--en:b27b891b-->
两边减去 $(1-\theta)f(\mathbf{x}^\star)$ 并除以 $\theta > 0$，即得 $f(\mathbf{x}^\star) \le f(\mathbf{y})$。$\blacksquare$

<!--en:6c1143fe-->
几何图像同样干脆利落：假如 $C$ 中任意某处存在严格更优的点 $\mathbf{y}$，那么从 $\mathbf{x}^\star$ 指向 $\mathbf{y}$ 的弦一开始就会向下倾斜，迫使图像在离 $\mathbf{x}^\star$ 任意近处跌破 $f(\mathbf{x}^\star)$，与局部最优矛盾。

<!--en:f62d9851-->
现在我们来运行开篇提到的实验，直观感受这条命题的数值表现。我们对碗函数 $(x - \tfrac12)^2$ 和双阱函数 $\phi$ 应用完全相同的梯度下降循环（步长 $0.05$，$600$ 步），起点均为 $[-1.5, 1.5]$ 上均匀抽取的同一批 $500$ 个点。由于步长很小，迭代点会顺坡滚下而不会越过中央隆起，因此在 $\phi$ 上每次运行都应落入其起点相对于局部最大值所在那一侧的谷底。我们通过求解 $\phi'(x) = 4x^3 - 4x + \tfrac12$ 的根算出局部最大值，并检验位于其右侧的起点比例是否与落入较浅右谷的运行比例一致。

<!--en:46aa4227-->
在碗函数上，全部 $500$ 次运行在数值舍入精度内都收敛到 $x = 0.5$。在双阱函数上，运行干净地分成两派：一派停在 $x \approx -1.0575$（$\phi \approx -0.515$），另一派停在 $x \approx 0.9304$（$\phi \approx 0.483$）——差了将近一整单位。分隔两个吸引盆的局部最大值位于 $x \approx 0.127$，因此均匀起点中落在其右侧的理论比例为 $(1.5 - 0.127)/3 \approx 0.458$。在不同随机抽样下，实测比例始终在 $46\%$ 上下几个百分点内浮动，在 $500$ 个起点的抽样噪声范围内与预测吻合。

<!--en:8ec25432-->
两次实验运行的是完全相同的优化器，改变的唯有目标函数。凸性消除了第二个吸引盆，但它本身并不保证梯度下降一定能走到最小值点——那仍然需要光滑性与安全步长，如 :numref:`subsec_mdl-gd-smoothness` 所示。

<!--en:a849caf9-->
### 一阶条件

<!--en:65c97375-->
弦条件的优势在于无需导数，但优化证明通常由梯度搭建。当 $f$ 可微时，凸性化作等价的一阶形式：任意一点处的切超平面都是整个函数的*全局下界*，

<!--en:84f06534-->
在 $f(x) = x^2$ 的 $x = 1$ 处检验一下：切线为 $1 + 2(y - 1) = 2y - 1$，图像与切线之间的竖直差为 $y^2 - (2y - 1) = (y - 1)^2 \ge 0$，对所有 $y$ 成立。不妨停下来体会 :eqref:`eq_mdl-opt-first-order` 有多强：在单个点 $\mathbf{x}$ 处算出的单个梯度，就在整个定义域的每一点上从下方托住了 $f$。本节余下的几乎每一个证明都建立在这条不等式之上。:numref:`fig_mdl-opt-chord-above-graph` 并排展示了前两种判定：弦在图像上方，切线在图像下方。

<!--en:992465aa-->
![两种等价条件。(a) 连接图像两点的弦位于图像上方：$f(\theta\mathbf{x}+(1-\theta)\mathbf{y})\le\theta f(\mathbf{x})+(1-\theta)f(\mathbf{y})$。(b) 任意一点的切线位于图像下方：$f(\mathbf{y})\ge f(\mathbf{x})+\nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x})$。](../img/mdl-opt-chord-above-graph.svg)

<!--en:995af2b5-->
### 二阶条件

<!--en:237024ae-->
对光滑目标而言，验证凸性最快的方法通常是矩阵检验。当 $f$ 在**开**凸定义域 $C$ 上二阶可微时，$f$ 是凸函数当且仅当其 Hessian 矩阵处处是半正定的：

<!--en:767c0037-->
在一维中这退化为微积分中熟悉的 $f''(x) \ge 0$：曲线向上弯曲。在 $d$ 维中，它表示穿过 $\mathbf{x}$ 的每一条一维切片都向上弯曲，因为 $\mathbf{v}^\top \nabla^2 f(\mathbf{x})\, \mathbf{v}$ 正是 $f$ 沿方向 $\mathbf{v}$ 的直线的二阶导数（:numref:`sec_mdl-multivariable_calculus`）。

<!--en:11f5ca83-->
这一矩阵检验瞬间搞定三个主力示例。第一，对称矩阵 $\mathbf{A}$ 定义的二次函数 $\tfrac12\mathbf{x}^\top \mathbf{A} \mathbf{x} + \mathbf{b}^\top\mathbf{x}$ 具有常 Hessian 矩阵 $\mathbf{A}$，因此它是凸函数当且仅当 $\mathbf{A} \succeq 0$。第二，设计矩阵 $\mathbf{X} \in \mathbb{R}^{n \times d}$（$n$ 个样本，$d$ 个权重）的最小二乘损失 $\tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ 的 Hessian 为 $\mathbf{X}^\top \mathbf{X}$；由于对所有 $\mathbf{v}$ 都有 $\mathbf{v}^\top \mathbf{X}^\top\mathbf{X} \mathbf{v} = \|\mathbf{X}\mathbf{v}\|^2 \ge 0$，最小二乘总是凸的（:numref:`subsec_mdl-psd`）。第三，标量函数 $e^x$、$-\log x$ 和 $x \log x$ 在各自定义域上都是凸函数，因为它们的二阶导数 $e^x$、$1/x^2$ 和 $1/x$ 处处为正。

<!--en:16be4dec-->
为何我们强调定义域 $C$ 必须是开集？在低维定义域上，只有留在 $C$ 内部的方向才算数：例如 $x^2 - y^2$ 限制在直线 $y = 0$ 上是凸函数，尽管其完整的二维 Hessian 矩阵是不定的。

<!--en:cd477d12-->
现在我们验证这三种判定刻画的正是同一类函数。证明分四小步，其中第二步最值得记住：在弦的*中间点*处套用切线下界会让梯度项相互抵消——稍后证明 Jensen 不等式也会用到完全相同的技巧。

<!--en:986a4d51-->
**命题**（三种刻画等价）。*设 $f$ 在开凸定义域 $C$ 上可微，则弦条件 :eqref:`eq_mdl-opt-chord` 与一阶条件 :eqref:`eq_mdl-opt-first-order` 等价。若 $f$ 二阶可微，则两者均等价于在 $C$ 上 $\nabla^2 f(\mathbf{x}) \succeq 0$。*

<!--en:e4bcfe29-->
**证明**。（*弦条件 $\Rightarrow$ 一阶条件*。）固定 $\mathbf{x}, \mathbf{y} \in C$ 与 $\theta \in (0, 1]$。在中间点 $\mathbf{x} + \theta(\mathbf{y} - \mathbf{x})$ 处应用弦不等式，两边减去 $f(\mathbf{x})$ 再除以 $\theta$：

<!--en:d53a5641-->
令 $\theta \downarrow 0$，左端趋近方向导数 $\nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x})$，即得 :eqref:`eq_mdl-opt-first-order`。

<!--en:e0c7e4fb-->
（*一阶条件 $\Rightarrow$ 弦条件*。）令 $\mathbf{z} = \theta\mathbf{x} + (1-\theta)\mathbf{y}$，在 $\mathbf{z}$ 处分别朝两个端点各套用一次切线下界：

<!--en:82d30ac3-->
将第一式乘以 $\theta$、第二式乘以 $1 - \theta$ 后相加，线性项合并为 $\nabla f(\mathbf{z})^\top(\theta\mathbf{x} + (1-\theta)\mathbf{y} - \mathbf{z}) = 0$，剩下的正是 :eqref:`eq_mdl-opt-chord`。

<!--en:477e3ca3-->
（*二阶条件 $\Rightarrow$ 一阶条件*。）定义 $g(t) = f(\mathbf{x} + t(\mathbf{y} - \mathbf{x}))$ 将 $f$ 限制在 $\mathbf{x}$ 与 $\mathbf{y}$ 之间的线段上。其二阶导数为 $g''(t) = (\mathbf{y} - \mathbf{x})^\top \nabla^2 f(\mathbf{x} + t(\mathbf{y} - \mathbf{x}))\,(\mathbf{y} - \mathbf{x}) \ge 0$。由带 Lagrange 余项的泰勒定理（:numref:`sec_mdl-single_variable_calculus`），存在 $\tau \in (0, 1)$ 使得 $g(1) = g(0) + g'(0) + \tfrac12 g''(\tau)$。舍去非负余项即得 :eqref:`eq_mdl-opt-first-order`。

<!--en:9e1372f8-->
（*一阶条件 $\Rightarrow$ 二阶条件*。）为导出矛盾，假设存在 $\mathbf{x} \in C$ 和方向 $\mathbf{v}$ 使得 $\mathbf{v}^\top \nabla^2 f(\mathbf{x})\, \mathbf{v} < 0$。沿 $\mathbf{v}$ 展开 $f$ 得

<!--en:27160f2f-->
对充分小的 $t > 0$，负的二次项压过 $o(t^2)$ 余项，导致 $f(\mathbf{x} + t\mathbf{v})$ 严格跌破切线值 $f(\mathbf{x}) + t \nabla f(\mathbf{x})^\top\mathbf{v}$，与 :eqref:`eq_mdl-opt-first-order` 矛盾。$\blacksquare$

<!--en:ef309e68-->
### 三种判定的数值检验

<!--en:1d016cbd-->
让我们在两个损失函数上对三种判定做数值检验：含 $n = 20$ 个随机样本与 $d = 2$ 个权重的最小二乘目标 $f(\mathbf{w}) = \tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$，以及开篇实验中的双阱函数 $\phi$。对最小二乘，我们其实已经知道违背量的精确公式：像处理 $x^2$ 那样展开平方，可得弦差（图像减弦）为 $-\tfrac12\theta(1-\theta)\|\mathbf{X}(\mathbf{u} - \mathbf{v})\|^2$，切线差（切线减图像）为 $-\tfrac12\|\mathbf{X}(\mathbf{v} - \mathbf{u})\|^2$，两者均非正。下面的代码在 $[-1.5, 1.5]^d$ 内对每个损失随机采样 $1{,}000$ 条弦与切线，报告各类最大违背量，并检查所有采样点上的最小 Hessian 特征值。

<!--en:8db38376-->
对最小二乘而言，没有一条采样弦落到图像下方，没有一条切线高过图像，Hessian 特征值也始终为正，完全符合代数预测。双阱函数则在三项检验中全线失守：最坏的弦在两谷之间切入图像下方近一个单位，切线穿透曲线，二阶导数在中央隆起处跌至 $-4$ 附近（该处 $\phi''(0) = -4$）。不过要注意检验之间的不对称性：随机采样可以*证伪*凸性——一条坏弦就足以给 $\phi$ 构造完备反例——但它永远无法*证明*凸性；对最小二乘，采样只是没找到反例而已。真正证明最小二乘凸性的是 Hessian 检验，因为 $\mathbf{X}^\top \mathbf{X}$ 在每个 $\mathbf{w}$ 处都是同一个半正定矩阵。

<!--en:f2f22fcf-->
### 严格凸与强凸

<!--en:a6b7b66f-->
普通凸性仍然允许任意平坦的区间，而在平坦区间上梯度下降可能慢得令人绝望。要保证快速收敛，我们需要曲率处处有远离零的正下界。三个简单函数刻画了这一层级，见 :numref:`fig_mdl-opt-convexity-hierarchy`(a)：直线 $f(x) = x$ 是凸的但非严格凸，因为它的弦直接贴在图像上；四次函数 $x^4$ 是严格凸的——其二阶导数 $12x^2$ 仅在 $0$ 处为零，因此斜率处处严格递增——但 $f''(0) = 0$ 使它在最小值点处完全平坦；相比之下，二次函数 $x^2$ 处处具有常曲率 $f''(x) = 2$。

<!--en:ffcfe37f-->
强凸性将这一观察转化为定量界。对 $\mu > 0$，若减去曲率为 $\mu$ 的二次函数后仍为凸函数——即 $h(\mathbf{x}) = f(\mathbf{x}) - \tfrac{\mu}{2}\|\mathbf{x}\|^2$ 是凸函数——则称 $f$ 是 **$\mu$-强凸**的。当 $f$ 可微时，对 $h$（其梯度为 $\nabla f(\mathbf{x}) - \mu\mathbf{x}$）应用一阶条件并利用恒等式 $\|\mathbf{y}\|^2 - \|\mathbf{x}\|^2 - 2\mathbf{x}^\top(\mathbf{y} - \mathbf{x}) = \|\mathbf{y} - \mathbf{x}\|^2$，即得等价不等式

<!--en:a585a5b1-->
从几何上看，$f$ 的图像不仅要位于 $\mathbf{x}$ 处切线的上方，还必须位于在该点相切且曲率为 $\mu$ 的抛物线上方。对 $h$ 应用二阶条件则给出矩阵判定：二阶可微函数 $f$ 是 $\mu$-强凸的当且仅当处处满足 $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I}$（$\mathbf{I}$ 为单位矩阵）。因此 $x^2$ 是 $2$-强凸的，而 $x^4$ 在 $0$ 的任意邻域上都不是强凸的，因为对任何 $\mu > 0$ 都有 $f''(0) = 0 < \mu$。顺带一提一个实用红利：向任意凸损失加上岭惩罚 $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ 都会立刻使总目标变为 $\lambda$-强凸，因为减去 $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ 就还原出原来的凸损失。权重衰减不只是缩小参数，它还保证了强凸性。

<!--en:93c9238c-->
![(a) 凸、严格凸与强凸：$x$ 的弦贴在图像上，$x^4$ 在原点平坦，$x^2$ 处处弯曲。(b) $\mu$-强凸且 $L$-光滑的函数（此处为 $f(x)=\tfrac12x^2+3\log\cosh x$）夹在 $x_0=1$ 处相切的两条抛物线之间，曲率分别为 $\mu=1$ 与 $L=4$，两者之比即为 $\kappa$。](../img/mdl-opt-convexity-hierarchy.svg)

<!--en:d5ffa2c7-->
强凸性是光滑性的自然对偶。回顾 :numref:`subsec_mdl-gd-smoothness`，当 $f$ 的梯度为 $L$-Lipschitz（$\|\nabla f(\mathbf{x}) - \nabla f(\mathbf{y})\| \le L\|\mathbf{x} - \mathbf{y}\|$）时称其为 **$L$-光滑**的；对二阶可微凸函数而言，这等价于 $\nabla^2 f \preceq L\mathbf{I}$。光滑性在图像上方架起二次天花板 $f(\mathbf{y}) \le f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \tfrac{L}{2}\|\mathbf{y} - \mathbf{x}\|^2$，强凸性则在下方垫起二次地板 :eqref:`eq_mdl-opt-strong-convexity`。两者共同将 $f$ 夹在曲率为 $\mu$ 与 $L$ 的两条相切抛物线之间，如 :numref:`fig_mdl-opt-convexity-hierarchy`(b) 对 $f(x) = \tfrac12 x^2 + 3\log\cosh x$ 所示——其二阶导数 $f''(x) = 1 + 3/\cosh^2 x$ 恰好介于 $\mu = 1$ 与 $L = 4$ 之间。

<!--en:fed5d6cb-->
比值 $\kappa = L/\mu$ 称为**条件数**，推广了我们在 :numref:`subsec_mdl-quadratic-model` 中为二次函数定义的特征值之比。在主线二次函数 $\tfrac12(x_1^2 + 1000\,x_2^2)$ 上，极端曲率为 $\mu = 1$ 与 $L = 1000$，给出 $\kappa = 10^3$。

<!--en:c8455b4b-->
### 次梯度

<!--en:69d13674-->
许多重要损失函数——如 $\ell_1$ 范数 $\|\mathbf{x}\|_1$ 与合页损失 $\max(0, 1 - z)$——带有尖角，在尖角处梯度不存在，:eqref:`eq_mdl-opt-first-order` 无法照搬。与其放弃切线下界，不如保留梯度所扮演的*角色*——提供全局线性下界——并将其直接升格为定义。若向量 $\mathbf{g}$ 对函数 $f$ 在 $\mathbf{x}$ 处满足

<!--en:46e4a657-->
则称其为**次梯度**。$\mathbf{x}$ 处全体次梯度组成的集合称为**次微分**，记作 $\partial f(\mathbf{x})$。凡凸函数 $f$ 可微之处，次微分退化为仅含单个向量的集合 $\{\nabla f(\mathbf{x})\}$；而在尖角处，它展开为一整片支撑斜率（:numref:`fig_mdl-opt-subgradient-fan`）。对于 $f(x) = |x|$ 在 $x = 0$ 处，任意斜率 $g \in [-1, 1]$ 都对所有 $y$ 满足 $|y| \ge g y$，因此 $\partial f(0) = [-1, 1]$；类似地，合页损失 $\max(0, 1 - z)$ 在尖角 $z = 1$ 处的次微分为 $\partial f(1) = [-1, 0]$。

<!--en:1c09a385-->
![在 $f(x) = |x|$ 的尖角处梯度不存在，但次微分是一个集合：每个斜率 $g \in \left(-1, 1\right)$ 都定义一条位于 V 形下方的支撑直线，两个极端斜率 $\pm 1$ 分别贴合左右两支，因此 $\partial f(0)$ 是从 $-1$ 到 $1$ 的整个区间。零斜率成员（橙色）就是最优性凭证 $0 \in \partial f(0)$：无需可微性即可认证尖角为最小值。](../img/mdl-opt-subgradient-fan.svg)

<!--en:656c7b8d-->
由此立即可得无导数最优性检验：$\mathbf{x}^\star$ 最小化 $f$ 当且仅当 $\mathbf{0} \in \partial f(\mathbf{x}^\star)$。证明只是一行同义反复：在 :eqref:`eq_mdl-opt-subgradient` 中令 $\mathbf{g} = \mathbf{0}$，即得对所有 $\mathbf{y}$ 有 $f(\mathbf{y}) \ge f(\mathbf{x}^\star)$，这恰是全局最小值的定义。

<!--en:e58b5bd5-->
凸函数是否总存在次梯度？在其定义域的每个内点处，答案是肯定的——我们稍后证明 Jensen 不等式正要依赖这一事实。在一维中其理由非常初等：对凸函数 $f$ 所在开区间上的任意三点 $a < b < c$，整理 $b$ 处的弦不等式得

<!--en:c948b032-->
也就是说，弦的斜率从左到右单调不减。因此，在任意内点 $x_0$ 处，差商 $q(x) = (f(x) - f(x_0))/(x - x_0)$ 关于 $x$ 单调不减，其单侧极限——左右导数 $f'_-(x_0) \le f'_+(x_0)$——必然存在且有限。于是每个斜率 $g \in [f'_-(x_0), f'_+(x_0)]$ 都是次梯度：对 $y > x_0$ 有 $q(y) \ge f'_+(x_0) \ge g$，整理得 $f(y) \ge f(x_0) + g(y - x_0)$；$y < x_0$ 的情形对称。

<!--en:4db7a88a-->
同样的保证推广到 $d$ 维：凸函数在其定义域的每个内点处至少有一个次梯度，因此总有一张支撑超平面能贴在图像下方（:citet:`Rockafellar.1970`；:citet:`Boyd.Vandenberghe.2004`，第 2.5 节）。下文将直接使用该结论而不作证明。不过要记住，作为搜索方向，次梯度远弱于真正的梯度：沿 $-\mathbf{g}$ 迈步未必能降低 $f$（例如在 $|x|$ 的最小值 $x = 0$ 处，合法次梯度 $g = \tfrac12$ 会把迭代点推到 $-\eta/2$，反而抬高损失）。正因如此，次梯度法需要递减步长，收敛缓慢，误差仅按 $1/\sqrt{k}$ 衰减。

<!--en:06502333-->
## 凸性的推论

<!--en:e1c57cd9-->
本书余下部分依托凸性的三大推论，而三者均源于同一个几何根源：从下方处处托住函数的支撑直线或超平面。对随机变量取平均，该下界化作 Jensen 不等式；在驻点处求值，它认证全局最优——深化了 :numref:`subsec_mdl-local-global` 仅凭弦条件所得的结论；沿梯度下降的各步累加，它把局部进展转化为全局收敛速率。Jensen 不等式自成一体，若你仅为优化而来，可直接跳至下一小节。

<!--en:89da2f99-->
### Jensen 不等式

<!--en:7cef0fc3-->
期望损失、平均对数似然与 KL 散度都面对同一个基本问题：平均值的 $f$ 与 $f$ 的平均值孰大孰小？最简单的两点例子就指明了不等号的方向。设 $Z$ 以各 $\tfrac12$ 的概率取 $0$ 和 $2$，令 $f(x) = x^2$。先求均值再算函数得 $f(\mathbb{E}[Z]) = f(1) = 1$，先算函数再求平均得 $\mathbb{E}[f(Z)] = \tfrac12 \cdot 0 + \tfrac12 \cdot 4 = 2$。两者的差 $1$ 正是 $Z$ 的方差；事实上，对 $f(x) = x^2$ 而言，差值 $\mathbb{E}[Z^2] - (\mathbb{E}[Z])^2$ 永远是方差。回看 :numref:`fig_mdl-opt-chord-above-graph`(a)：弦不等式正是在对权重为 $\theta$ 与 $1 - \theta$ 的两点分布做完全相同的比较，前面为 $x^2$ 算出的间隙 $\theta(1-\theta)(x - y)^2$ 也正是该分布的方差。

<!--en:865080bc-->
这一论证绝不限于两点。归纳应用 :eqref:`eq_mdl-opt-chord`（练习 :exref:`ex_mdl-convexity-prove-jensen-s-finite`）即得有限形式

<!--en:1c0a0085-->
既然非负且和为一的权重定义了点集 $\mathbf{x}_i$ 上的离散概率分布，自然的推广便是将有限加权平均替换为任意期望。

<!--en:ec16afbb-->
**命题**（Jensen 不等式）。*设 $f$ 在凸集 $C \subseteq \mathbb{R}^d$ 上是凸函数，$\mathbf{Z}$ 是取值于 $C$ 的随机向量，满足 $\mathbb{E}\|\mathbf{Z}\| < \infty$ 且均值 $\mathbf{m} = \mathbb{E}[\mathbf{Z}]$ 位于 $C$ 的内部。则*

<!--en:3485b54c-->
*若 $f$ 严格凸，则等号成立当且仅当 $\mathbf{Z} = \mathbf{m}$ 以概率一成立。*

<!--en:4cb30ec0-->
**证明**。因为 $\mathbf{m}$ 位于 $C$ 内部，$f$ 至少存在一个次梯度 $\mathbf{g} \in \partial f(\mathbf{m})$。$\mathbf{m}$ 处的支撑超平面同时从下方界定了 $f$ 的每个样本取值：由 :eqref:`eq_mdl-opt-subgradient`，

<!--en:7ff0f251-->
两边取期望。由于 $\mathbb{E}[\mathbf{Z} - \mathbf{m}] = \mathbf{0}$，线性项消去，留下 $\mathbb{E}[f(\mathbf{Z})] \ge f(\mathbf{m})$。当 $f$ 严格凸时，该支撑超平面*仅*在 $\mathbf{m}$ 处接触图像：假如它还在某点 $\mathbf{x} \neq \mathbf{m}$ 处接触图像，严格凸性将迫使 $f\bigl(\tfrac{\mathbf{x} + \mathbf{m}}{2}\bigr) < \tfrac12 f(\mathbf{x}) + \tfrac12 f(\mathbf{m})$，使图像在中点处严格跌破支撑超平面，矛盾。因此只要 $\mathbf{Z} \neq \mathbf{m}$，逐点不等式就严格成立，因此期望取等号迫使 $\mathbf{Z} = \mathbf{m}$ 以概率一成立。$\blacksquare$

<!--en:8ec1afc7-->
附带好处是，同一逐点下界说明 $f(\mathbf{Z})$ 被一个可积随机变量从下方界定，因此 $\mathbb{E}[f(\mathbf{Z})]$ 始终良定义（可能为 $+\infty$，此时不等式平凡成立）。通俗地说，保持均值不变而把随机变量拉散，只会增大凸函数的期望值。对凹函数 $f$，不等号反转：$\mathbb{E}[f(\mathbf{Z})] \le f(\mathbb{E}[\mathbf{Z}])$。

<!--en:12ebdb6d-->
在机器学习中，Jensen 不等式最常见的应用是证明 KL 散度永不为负；:numref:`sec_mdl-information_theory` 将以 Gibbs 不等式之名再次遇见同一结论。

<!--en:9f86bada-->
**推论**（KL 散度的非负性）。*设 $p$ 与 $q$ 是同一有限字母表上的概率分布，且凡 $p(x) > 0$ 处均有 $q(x) > 0$，则*

<!--en:3dbf6202-->
*等号成立当且仅当 $p = q$。*

<!--en:5e9dad9b-->
**证明**。抽取 $Z \sim p$，对严格凸函数 $-\log$ 与正随机变量 $R = q(Z)/p(Z)$ 应用 Jensen 不等式：

<!--en:3c3d5ca9-->
其中最后一步用到了 $\sum_{x : p(x) > 0} q(x) \le 1$。由 Jensen 不等式的取等条件，等号成立当且仅当 $R$ 以概率一为常数且 $q$ 在 $p$ 的支集外不分配概率质量——即 $q = c\,p$ 且 $c = 1$。$\blacksquare$

<!--en:b001c2ef-->
将同一思路应用于凹函数 $\log$，即得经典的**算术–几何均值不等式**：对任意正数 $x_1, \ldots, x_N$，凹性给出 $\log\bigl(\tfrac1N \sum_i x_i\bigr) \ge \tfrac1N \sum_i \log x_i$，两边取指数得

<!--en:7a07b059-->
因为 $\log$ 严格凹，等号成立当且仅当所有 $x_i$ 相等。同样，:numref:`sec_mdl-latent-em-elbo` 中从下方界定期望之对数的证据下界（ELBO），也是对 $\log$ 直接应用 Jensen 不等式的产物。

<!--en:5f110595-->
我们来数值检验 Jensen 间隙以及 KL 散度的取等情形。首先，对 $Z \sim \mathcal{N}(0, 1)$ 与 $f(x) = e^x$，两边皆有闭式解——$\mathbb{E}[e^Z] = \sqrt{e} \approx 1.649$ 对 $e^{\mathbb{E}[Z]} = 1$——看看蒙特卡罗估计与之贴合多紧。其次，当通过 $(1 - \varepsilon)p + \varepsilon q$ 将 $q$ 逐渐混入 $p$ 时，KL 散度消失得多快：随 $\varepsilon$ 线性下降，还是更快？

<!--en:1ca47878-->
蒙特卡罗均值正好落在 $1.65$ 对 $1.00$ 附近；增大样本量会压缩估计噪声，但结构性的 Jensen 间隙纹丝不动。在 KL 实验中，散度的消失速度远快于 $\varepsilon$：$\varepsilon$ 每缩小为原来的十分之一，中位散度就缩小为原来的约百分之一。展开对数即可揭示原因：一旦对每个 $x$ 都有 $\varepsilon\,q(x)/p(x)$ 很小，便有 $D_{\textrm{KL}}(p \,\|\, (1-\varepsilon)p + \varepsilon q) \approx \tfrac{\varepsilon^2}{2}\sum_x (q(x) - p(x))^2/p(x)$。（$p$ 对某符号赋予极小概率的分布对最晚进入这一二次区域，因此我们报告中位数而非最大值。）散度以二次速率趋近于零，仅在极限 $q \to p$ 处取等。

<!--en:5a805be6-->
### 局部与全局最小值

<!--en:ef4ab970-->
我们已经证明凸函数的每个局部最小值都是全局最小值（:numref:`subsec_mdl-local-global`）。三条伴随性质同样信手拈来，每条只需一行：第一，全体全局最小值点的集合是凸集——若 $\mathbf{x}$ 与 $\mathbf{y}$ 都达到最小值 $f^\star$，弦不等式迫使两者间的每一点都不高于 $f^\star$。第二，对开集上的可微凸函数 $f$，$\nabla f(\mathbf{x}) = \mathbf{0}$ 立即推出 $f(\mathbf{x}) = f^\star$，因为零梯度下的一阶条件写作对所有 $\mathbf{y}$ 有 $f(\mathbf{y}) \ge f(\mathbf{x})$。第三，小梯度保证小次优差距：将一阶条件指向最小值点 $\mathbf{x}^\star$，得 $f(\mathbf{x}) - f^\star \le \nabla f(\mathbf{x})^\top(\mathbf{x} - \mathbf{x}^\star) \le \|\nabla f(\mathbf{x})\|\,\|\mathbf{x} - \mathbf{x}^\star\|$。由此，:numref:`subsec_mdl-gd-smoothness` 中的驻点结论——$\eta = 1/L$ 的梯度下降将最小梯度范数压向零——在凸目标上升级为对*损失值本身*的保证，只要迭代点与 $\mathbf{x}^\star$ 的距离保持有界。在 :numref:`subsec_mdl-convergence-rates` 中我们将证明距离确实有界，并定出精确速率。

<!--en:d8e6b35a-->
需要注意普通凸性*不*保证的两件事：最小值点未必唯一（凸函数可以沿一整条线段保持平坦），甚至未必存在（$e^x$ 在 $x \to -\infty$ 时趋近 $0$ 却永不达到）。严格凸性排除了多个最小值点，强凸性则同时保证存在性与唯一性。

<!--en:f07bf119-->
**命题**（唯一性）。*严格凸函数 $f$ 至多有一个最小值点。在具有非空内部的非空闭凸集 $C$ 上，连续的 $\mu$-强凸函数 $f$ 恰有唯一一个最小值点。*

<!--en:10ba11d5-->
**证明**。假设 $\mathbf{x} \neq \mathbf{y}$ 均为达到最小值 $f^\star$ 的全局最小值点，则在 $\theta = \tfrac12$ 处应用严格弦不等式得其中点满足 $f\bigl(\tfrac{\mathbf{x} + \mathbf{y}}{2}\bigr) < f^\star$，矛盾。因为强凸蕴含严格凸，只需再证存在性。我们针对 $C = \mathbb{R}^d$ 上的可微 $f$ 给出证明，这已覆盖本书的无约束损失；一般情形只需在 $C$ 的某个内点取 $f - \tfrac{\mu}{2}\|\cdot\|^2$ 的次梯度，步骤完全相同。固定任意起点 $\mathbf{x}_0$。在 :eqref:`eq_mdl-opt-strong-convexity` 中，线性项至少为 $-\|\nabla f(\mathbf{x}_0)\|\,\|\mathbf{y} - \mathbf{x}_0\|$，因此只要 $\|\mathbf{y} - \mathbf{x}_0\| > 2\|\nabla f(\mathbf{x}_0)\|/\mu$ 就有 $f(\mathbf{y}) > f(\mathbf{x}_0)$。于是下水平集 $\{\mathbf{y} : f(\mathbf{y}) \le f(\mathbf{x}_0)\}$ 有界，且 $f$ 的连续性保证它是闭集。非空有界闭集上的连续函数必达最小值，而该下水平集上的最小值自动就是 $\mathbb{R}^d$ 上的全局最小值。$\blacksquare$

<!--en:53e948e4-->
关于 $C$ 与连续性的技术假设仅仅用于排除在定义域边界突然向上跳跃的病态函数，本书损失函数从不出现这类情况。相反，$e^x$ 缺少最小值点的现象会真实出现在机器学习中：练习 :exref:`ex_mdl-convexity-minimizer-existence` 将其直接追溯到线性可分数据上的逻辑回归。

<!--en:268ca032-->
### 收敛速率

<!--en:ff0caaf1-->
凸性告诉我们梯度下降停在*哪里*，却没说它走得*多快*——而在速度上，普通凸性承诺的少得出人意料。对比 $f(x) = x^2$ 与 $f(x) = x^4$：两者都严格凸且有唯一最小值点 $0$，但只有 $x^2$ 强凸。我们在两个函数上从 $x_0 = 1$ 出发运行完全相同的梯度下降循环（$\eta = \tfrac18$，$10^4$ 步），看看它们的表现有多大悬殊。

<!--en:b0ddb527-->
反差极为强烈。在 $x^2$ 上，每步都将迭代点乘以常数因子 $1 - 2\eta = 0.75$，仅 $49$ 步便压到 $10^{-6}$ 以下，损失几乎瞬间跌出图底。相比之下，在 $x^4$ 上每步把 $x_k$ 乘以 $1 - 4\eta x_k^2$，随着迭代点接近 $0$ 处的平坦谷底，收缩因子越来越贴近 $1$。打印出的乘积 $x_k\sqrt{k}$ 稳定在 $1$ 附近，表明 $x_k$ 仅以 $1/\sqrt{k}$ 衰减，$10{,}000$ 步后仍停在 $0.01$。在对数–对数坐标图上，损失差距 $x_k^4$ 因此描出斜率为 $-2$ 的直线。严格凸性虽排除了多最小值，却保证不了快速收敛；几何收敛速率必须要有 $\mu > 0$。

<!--en:ccc25186-->
下面两条命题将这一对比彻底一般化：每个光滑强凸函数都像 $x^2$ 一样几何收敛，而缺少 $\mu > 0$ 时我们只能保证 $O(1/k)$ 的衰减。两条证明都从 :numref:`subsec_mdl-gd-smoothness` 的**下降引理**出发：对 $L$-光滑函数 $f$ 与梯度步 $\mathbf{x}_{k+1} = \mathbf{x}_k - \tfrac1L\nabla f(\mathbf{x}_k)$，

<!--en:cd59d500-->
每一步至少将目标降低 $\|\nabla f(\mathbf{x}_k)\|^2/(2L)$。在一般非凸函数上，这只能证明梯度趋近于零。凸性补上了梯度与次优差距之间缺失的一环：只要 $f(\mathbf{x}_k) - f^\star$ 仍然较大，梯度就必然足够大以推动持续进展，迭代点绝不会在远离最优解处停滞。

<!--en:acabd28d-->
**命题**（光滑凸函数上的梯度下降）。*设 $f$ 为凸且 $L$-光滑函数，具有最小值点 $\mathbf{x}^\star$。取 $\eta = 1/L$ 的梯度下降对所有 $k \ge 1$ 满足*

<!--en:c746bd44-->
因此损失差距至少按 $1/k$ 衰减，系数由光滑常数与初始距离平方决定。代入数字感受一下：若 $L = 1$ 且 $\|\mathbf{x}_0 - \mathbf{x}^\star\| = 10$，上界为 $50/k$，保证在 $5{,}000$ 步内将差距压到 $10^{-2}$ 以下。

<!--en:ede5f310-->
**证明**。将下降引理与在 $\mathbf{x}_k$ 处朝向最优解套用的一阶条件 :eqref:`eq_mdl-opt-first-order`（$f(\mathbf{x}_k) - f(\mathbf{x}^\star) \le \nabla f(\mathbf{x}_k)^\top(\mathbf{x}_k - \mathbf{x}^\star)$）结合：

<!--en:1bda333e-->
接下来是精妙的一步：配方将右端化作两个到 $\mathbf{x}^\star$ 距离平方之差，

<!--en:357c2142-->
注意第二个范数正是 $\|\mathbf{x}_{k+1} - \mathbf{x}^\star\|^2$。对 $j = 0, \ldots, k - 1$ 求和，右端干净地裂项相消：

<!--en:7528e2f5-->
由于下降引理保证 $f(\mathbf{x}_j)$ 单调不增，末项 $f(\mathbf{x}_k) - f(\mathbf{x}^\star)$ 是总和中的最小项，于是 $k\left(f(\mathbf{x}_k) - f(\mathbf{x}^\star)\right)$ 不超过总和。两边除以 $k$ 即得 :eqref:`eq_mdl-opt-rate-convex`。$\blacksquare$

<!--en:c6a596ad-->
该证明有两点值得留意。第一，维数 $d$ 从未出现：拥有十亿权重、但 $L$ 与初始距离相同的模型享有完全一样的最坏情况保证。第二，求和之前的单步不等式左端非负（$f(\mathbf{x}_{k+1}) - f^\star \ge 0$），迫使 $\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| \le \|\mathbf{x}_k - \mathbf{x}^\star\|$：每一步都单调靠近每一个最小值点。

<!--en:1cab575b-->
加入强凸性将这一 $1/k$ 衰减升级为几何速率。

<!--en:0dbd6b5d-->
**命题**（强凸下的线性速率）。*设 $f$ 为 $\mu$-强凸且 $L$-光滑函数，最小值点为 $\mathbf{x}^\star$。取 $\eta = 1/L$ 的梯度下降满足*

<!--en:01106eb8-->
换言之，每次迭代至少削去剩余损失差距的 $\mu/L = 1/\kappa$。

<!--en:3e2f2a65-->
**证明**。证明分两小步。首先，强凸性用次优差距从下方界定梯度范数平方。对 :eqref:`eq_mdl-opt-strong-convexity` 两边关于 $\mathbf{y}$ 取最小值：左端达到 $f(\mathbf{x}^\star)$，右端是关于 $\mathbf{y}$ 的简单二次函数，在 $\mathbf{y} = \mathbf{x} - \tfrac{1}{\mu}\nabla f(\mathbf{x})$ 处取最小值 $f(\mathbf{x}) - \tfrac{1}{2\mu}\|\nabla f(\mathbf{x})\|^2$。整理即得

<!--en:98fe0429-->
其次，将 :eqref:`eq_mdl-opt-pl` 直接代入下降引理：

<!--en:99bbb3a5-->
将这一收缩关系重复应用 $k$ 次即证毕。$\blacksquare$

<!--en:d5ce0f53-->
仔细审视证明的后半段：它压根没有用到凸性，只用到了不等式（:eqref:`eq_mdl-opt-pl`）。我们将在 :numref:`subsec_mdl-beyond-convexity` 回到这一令人惊讶的事实。同时注意相比非强凸情形的巨大提速：达到相对精度 $\epsilon$ 现在只需约 $\kappa \log(1/\epsilon)$ 步而非 $O(1/\epsilon)$ 步。在 $\kappa = 10^3$ 的主线二次函数上，按此上界获得六位精度（$(1 - 10^{-3})^k \le 10^{-6}$）约需 $13{,}800$ 步。

<!--en:b382bfd5-->
:eqref:`eq_mdl-opt-rate-strong` 在实践中究竟有多紧？我们在一个人为构造、Hessian $\mathbf{X}^\top\mathbf{X}$ 的特征值为 $1$ 和 $10$（$\mu = 1$，$L = 10$，$\kappa = 10$）的最小二乘问题上实测一下。取 $\eta = 1/L$ 运行梯度下降，追踪相邻两步损失差距的实际比值 $(f(\mathbf{w}_{k+1}) - f^\star)/(f(\mathbf{w}_k) - f^\star)$。

<!--en:5bc5eb4b-->
我们的上界承诺每步收缩因子为 $0.9$，但从第二步起实测比值却是 $0.81$——恰好是 $(1 - \mu/L)^2$。（第一步比值取决于随机初始方向，每次运行各不相同。）在 $\mathbf{X}^\top\mathbf{X}$ 的特征向量坐标系中看这一更新，真相立现：取 $\eta = 1/L$ 时，第一步把 $\mathbf{w} - \mathbf{w}^\star$ 的陡峭特征分量乘以 $1 - L/L = 0$，将其彻底清零。在二维中只剩下慢分量；它到 $\mathbf{w}^\star$ 的距离每步收缩 $1 - \mu/L$，因此与距离平方成正比的损失差距每步收缩 $(1 - \mu/L)^2$。在更高维中，随着较快特征分量衰减，该比值会逐渐爬向 $(1 - \mu/L)^2$。

<!--en:98c55b1d-->
我们简短的证明在收缩因子上放宽了一个平方。更精细的分析表明，在*每个* $L$-光滑且 $\mu$-强凸函数上，$\eta = 1/L$ 的梯度下降实际上每步都将 $f - f^\star$ 收缩 $(1 - \mu/L)^2$ :cite:`Taylor.Hendrickx.Glineur.2018`，且二次函数恰好取等；练习 :exref:`ex_mdl-convexity-distance-contraction` 证明了紧密相关的上界 $\kappa(1 - \mu/L)^{2k}$。回到 $\kappa = 10^3$ 的主线二次函数，在损失差距上获得六位精度（对应到最小值距离的三位精度），按简短上界约需 $13{,}800$ 步，按真实速率 $(1 - \mu/L)^2$ 约需 $6{,}900$ 步，而改用最优固定步长 $\eta = 2/(\mu + L)$ 则再减半至 $3{,}454$ 步——这正是 :numref:`sec_mdl-gradient-based-optimization` 在同一步长下为距离获得六位精度所计 $6{,}908$ 步的一半。一个两倍来自证明的松弛，另一个两倍来自步长翻倍。

<!--en:f4bde6c4-->
## 识别凸性

<!--en:83281031-->
全局最优性与简洁收敛速率只有在我们能判断给定损失函数是否凸时才派得上用场。手工计算 Hessian 很快就会变得繁琐（而且在尖角处完全失效），因此实践中我们很少从头检验凸性，而是通过将简单凸模块组合起来识别凸目标。

<!--en:3cd93f17-->
### 凸函数运算律

<!--en:28eb4318-->
四条初等运算保持凸性，机器学习中几乎所有凸损失都是仅凭这四条法则由基本凸原子拼装而成的。

<!--en:332dc3eb-->
1. **非负加权和**。若 $f_1, \ldots, f_m$ 均为凸函数且 $w_i \ge 0$，则 $\sum_i w_i f_i$ 为凸函数：只需将每个 $f_i$ 的弦不等式乘以 $w_i$ 后相加即可。特别地，在训练集上对凸单样本损失求平均必然得到凸目标。

<!--en:892140b2-->
2. **仿射前复合**。若 $f$ 为凸函数，则 $\mathbf{x} \mapsto f(\mathbf{A}\mathbf{x} + \mathbf{b})$ 亦为凸函数：仿射映射以完全相同的权重 $\theta$ 将 $\mathbf{x}$ 与 $\mathbf{y}$ 之间的线段映到像点之间的线段上，弦不等式直接传递。因此，凡关于模型*预测值*凸的损失，自动关于生成这些预测的*线性模型权重*也是凸的。

<!--en:d752cea1-->
3. **逐点最大值与上确界**。若每个 $f_i$ 均为凸函数，则 $\max_i f_i$ 亦为凸函数。最快的证明使用上方图：逐点最大值的上方图是各个上方图的交集，而凸集的交集仍为凸集。由此可知，任意一族仿射函数的上包络都是凸函数，无论该族有多庞大。

<!--en:f0dfff30-->
4. **单调复合**。若 $g$ 为凸函数，且 $h$ 既凸*又单调不减*，则复合函数 $h \circ g$ 为凸函数。两行即可证明：

   $$
   h\bigl(g(\theta\mathbf{x} + (1-\theta)\mathbf{y})\bigr)
   \;\le\; h\bigl(\theta g(\mathbf{x}) + (1-\theta) g(\mathbf{y})\bigr)
   \;\le\; \theta\, h(g(\mathbf{x})) + (1-\theta)\, h(g(\mathbf{y})),
   $$

   其中第一个不等号用到了 $g$ 的凸性与 $h$ 的单调性，第二个不等号用到了 $h$ 的凸性。切莫忘记对 $h$ 的单调性要求：$h(t) = t^2$ 是凸的但非单调不减，将它与凸函数 $g(x) = x^2 - 1$ 复合会产生非凸双阱 $(x^2 - 1)^2$（再加上 $x/2$ 即得 $\phi$）。

<!--en:90e53495-->
这四条法则一举认证了几乎所有标准凸损失。合页损失 $\max(0, 1 - y\,\mathbf{w}^\top\mathbf{x})$ 是关于 $\mathbf{w}$ 的两个仿射函数的最大值（法则 3 与法则 2）。$\ell_1$ 范数 $\|\mathbf{w}\|_1 = \sum_i \max(w_i, -w_i)$ 是若干仿射函数最大值的和（法则 1、3 与 2）。逻辑回归损失 $\log(1 + e^{-y\,\mathbf{w}^\top\mathbf{x}})$ 从标量函数 $t \mapsto \log(1 + e^t)$ 出发——它因二阶导数 $e^t/(1 + e^t)^2$ 严格为正而为凸——再与仿射映射前复合（法则 2）并在训练样本上求和（法则 1）。向上述任一损失加上岭惩罚 $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ 都会得到强凸目标。但需留意，法则 3 并不会自动将凸性升级为强凸性：$\max(x^2, 1 - x)$ 是凸的，但在 $x^2 = 1 - x$ 两根之间的整个区间 $(-1.618, 0.618)$ 上，它等于平坦的仿射直线 $1 - x$，因此不是强凸的。

<!--en:08fc6ea5-->
留意清单中醒目缺席的一项：与既非仿射也非凸的内层映射复合。两层神经网络 $\mathbf{W}_2\,\mathrm{relu}(\mathbf{W}_1\mathbf{x})$ 关于权重恰好就是这样的复合，而凸性正是在此处崩塌（:numref:`subsec_mdl-beyond-convexity`）。

<!--en:1c77ea07-->
### Log-Sum-Exp 与 Softmax 协方差

<!--en:97aa70eb-->
有一个基础损失恰好落在上述四条法则之外：位于每个 softmax 交叉熵损失核心的 log-sum-exp 函数 $\mathrm{lse}(\mathbf{x}) = \log \sum_{i=1}^d e^{x_i}$。几何上看，$\mathrm{lse}(\mathbf{x})$ 是 $\max_i x_i$ 的光滑上近似，超出幅度绝不超过 $\log d$。与其强行套用复合法则，不如直接通过其 Hessian 矩阵认证凸性——结果它竟然拥有极其清澈的概率解释。

<!--en:433510e8-->
**命题**（log-sum-exp 是凸函数）。*$\mathrm{lse}$ 在 $\mathbf{x}$ 处的 Hessian 矩阵为*

<!--en:b75a86fd-->
*这正是从 $\mathbf{s}$ 中抽取的类别独热编码的协方差矩阵。由于每个协方差矩阵都半正定，$\mathrm{lse}$ 是凸函数。*

<!--en:b7f541a3-->
**证明**。求一次偏导得 $\partial\, \mathrm{lse} / \partial x_i = e^{x_i} / \sum_k e^{x_k} = s_i$，因此 $\mathrm{lse}$ 的梯度就是 softmax 向量 $\mathbf{s}$。再用商法则对 $s_i = e^{x_i}/\sum_k e^{x_k}$ 求一次偏导，得

<!--en:ec5af53f-->
这正是 $\mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$ 的第 $(i, j)$ 个元素（与 :numref:`sec_mdl-matrix-calculus` 中推导的 softmax 雅可比矩阵相同）。现在设 $Y$ 是按概率 $P(Y = i) = s_i$ 抽取的随机类别索引，$\mathbf{e}_Y$ 为其独热向量。于是 $\mathbb{E}[\mathbf{e}_Y] = \mathbf{s}$ 且 $\mathbb{E}[\mathbf{e}_Y \mathbf{e}_Y^\top] = \mathrm{diag}(\mathbf{s})$，因此该 Hessian 恰为 $\textrm{Cov}(\mathbf{e}_Y) = \mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$。任意协方差矩阵均半正定；显式地，对任意方向 $\mathbf{v}$，

<!--en:ec06593b-->
换句话说，log-sum-exp 沿方向 $\mathbf{v}$ 的曲率，不过是分量 $v_Y$ 在 softmax 分布下的方差。

<!--en:5658f425-->
这一公式立即带来三条实用推论。第一，作为 logit 函数的交叉熵损失 $\ell(\mathbf{z}) = \mathrm{lse}(\mathbf{z}) - z_y$（$y$ 为真实类别）是 log-sum-exp 减去线性项，因而是凸函数。第二，softmax 回归（:numref:`sec_softmax`）将仿射 logit $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$ 送入 $\ell(\mathbf{z})$，由法则 2 可知损失关于权重是凸的：在固定特征上训练线性分类器永远是凸优化问题。第三，方差公式立即预测沿全一向量 $\mathbf{1}$ 方向存在*零*特征值，因为当所有分量 $v_i$ 相等时 $\textrm{Var}(v_Y) = 0$。这一平坦方向反映了平移不变性 $\mathrm{lse}(\mathbf{x} + c\mathbf{1}) = \mathrm{lse}(\mathbf{x}) + c$，正是它使数值稳定的 softmax 成为可能。完全相同的雅可比矩阵 $\mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$ 也支配着每个注意力头的反向传播，因为注意力权重正是查询–键分数的 softmax（:numref:`sec_attention-scoring-functions`）。

<!--en:c0f7d4e9-->
log-sum-exp 的曲率最大能有多大？正如练习 :exref:`ex_mdl-convexity-smoothing-maximum` 所证，无论 logit 取何值，其 Hessian 的任何特征值都不会超过 $\tfrac12$，因此 $\tfrac12$ 是一个全局光滑常数。这一上限在何处被逼近？典型 logit 下的曲率又有多大？下面我们抽取 $10{,}000$ 个随机六类 logit 向量，按温度乘子 $c$ 缩放它们，并报告所有抽样中的最大 Hessian 特征值与中位数。

<!--en:bd729257-->
正如预测，最大特征值从未超过 $\tfrac12$，证实 softmax 交叉熵在任意温度下关于 logit 都是 $\tfrac12$-光滑的。当 logit 较小时（$c = 0.1$），softmax 在六个类别上几乎均匀分布，曲率徘徊在 $\tfrac16$ 略上方。在中等尺度下，典型曲率见顶，中位数接近 $0.3$。然而一旦继续增大 $c$，两极分化便出现：典型样本变得高度自信（接近独热），中位曲率塌缩趋零——损失在自信预测附近几乎完全平坦；与此同时，$10{,}000$ 次抽样中的*最大值*却攀向 $\tfrac12$，它来自极少数前两大 logit 几乎打平、softmax 将概率均分给两个类别的样本。

<!--en:b5b089fc-->
## 超越凸性

<!--en:d7a42409-->
深度神经网络的损失曲面并非凸的。在这最后一小节中，我们仅用两个标量权重说明其原因，找出无需凸性仍能保留梯度下降线性收敛速率的较弱条件，并探讨当存在无穷多个全局最小值点时，优化器如何从中选出唯一解。

<!--en:c66d598f-->
### 非凸网络

<!--en:6a58ade7-->
考虑 $f(a, b) = (ab - 1)^2$：平方损失下两个标量权重串联而成的线性模型——最简单的“深度”网络。如 :numref:`fig_mdl-opt-factored-model` 所示，其全局最小值点构成双曲线 $\{ab = 1\}$。我们在 :numref:`subsec_mdl-why-convexity-matters` 中证明了任何凸函数的最小值点集必为凸集，但双曲线显然非凸：两个最小值点 $(1, 1)$ 与 $(-1, -1)$ 的中点是原点 $(0, 0)$，此处 $f(0, 0) = 1$ 远高于最小值 $0$。原点是驻点而非最小值——其 Hessian $\nabla^2 f(0, 0)$ 的特征值为 $\pm 2$，是一个鞍点。

<!--en:e46f10de-->
![双权重模型 $(ab-1)^2$。其最小值点构成双曲线 $ab=1$，并非凸集：$(1,1)$ 与 $(-1,-1)$ 的中点是原点，此处 $f=1$ 且 Hessian 特征值为 $\pm2$。](../img/mdl-opt-factored-model.svg)

<!--en:90b1a8e7-->
真实神经网络失去凸性的结构性原因与此一脉相承。将任意一层的隐藏单元连同其输入与输出权重一并置换，不会改变网络的输入–输出函数，因此每个最小值点都自动伴随着海量散布在参数空间中的对称副本。一般而言这些副本互不相同，对其中两个求平均会改变网络函数并抬高损失，正如对 $(1, 1)$ 与 $(-1, -1)$ 求平均会落到原点的鞍点上。包含多个不同点却不包含其中点的最小值点集，绝不可能属于任何凸目标。

<!--en:d0bed95d-->
即便只有两个 ReLU 单元的微型网络也已表现出这一失效。在 $v_1\,\mathrm{relu}(w_1 x) + v_2\,\mathrm{relu}(w_2 x)$ 中，参数向量 $(w_1, v_1, w_2, v_2) = (1, 1, -1, 1)$ 计算的是 $|x|$，交换两个单元同样精确计算 $|x|$。但对这两个参数向量取平均会把输入权重抵消为零，使整个网络塌缩为零函数。

<!--en:5593b62f-->
### Polyak–Łojasiewicz 条件

<!--en:7fdb4db3-->
还记得我们是如何证明强凸下的线性收敛速率的吗？证明*仅仅*在第一步用到了凸性，以导出 :eqref:`eq_mdl-opt-pl`；第二步压根没有碰过凸性。这条中间不等式有自己的名字：若下确界为 $f^\star$ 的函数 $f$ 对所有 $\mathbf{x}$ 满足 $\tfrac12\|\nabla f(\mathbf{x})\|^2 \ge \mu\,(f(\mathbf{x}) - f^\star)$（常数 $\mu > 0$），则称其满足 **Polyak–Łojasiewicz 不等式**（PL 不等式）——由 Polyak 与 Łojasiewicz 于 1963 年独立提出 :cite:`Polyak.1963,Lojasiewicz.1963`。直观地说，它要求梯度只有在损失已经接近最优处才允许很小。

<!--en:de626095-->
**命题**（PL 条件下的线性速率）。*设 $f$ 为 $L$-光滑函数，存在下界 $f^\star = \inf f$，且满足常数为 $\mu$ 的 PL 不等式。则取 $\eta = 1/L$ 的梯度下降满足 $f(\mathbf{x}_k) - f^\star \le (1 - \mu/L)^k\,(f(\mathbf{x}_0) - f^\star)$。*

<!--en:a470dc02-->
**证明**。原样重复强凸证明的后半段即可：将下降引理与 PL 不等式结合得 $f(\mathbf{x}_{k+1}) - f^\star \le (1 - \mu/L)(f(\mathbf{x}_k) - f^\star)$ :cite:`Karimi.Nutini.Schmidt.2016`，迭代 $k$ 次证毕。$\blacksquare$

<!--en:48619841-->
PL 条件之所以极具吸引力，在于它对非凸性的包容度极大。PL 函数可以拥有多个最小值点、平坦的最小值流形，甚至负曲率区域。但有两件事绝无商量余地：每个驻点都必须是全局最小值点（因为 $\nabla f(\mathbf{x}) = \mathbf{0}$ 迫使 $f(\mathbf{x}) = f^\star$），*并且* $f - f^\star$ 离开最小值点集时至少要以二次速率增长。四次函数 $x^4$ 说明了第二条为何不可或缺：它只有一个驻点即全局最小值，却不满足 PL 条件，因为当 $x \to 0$ 时 $\tfrac12 f'(x)^2 = 8x^6$ 对任何 $\mu > 0$ 都无法保持在 $\mu x^4$ 之上。这正是 :numref:`subsec_mdl-convergence-rates` 中梯度下降在 $x^4$ 上步履维艰的原因。简而言之，强凸蕴含 PL（如前所证），但逆命题不成立。

<!--en:6c7efbd6-->
非凸 PL 函数的经典例子是 $f(x) = x^2 + 3\sin^2 x$，其二阶导数 $2 + 6\cos 2x$ 低至 $-4$、高至 $L = 8$。我们在 $[-5, 5]$ 上数值估计它的 PL 常数，并以步长 $\eta = \tfrac1{16} = 1/(2L)$ 从 $x_0 = 4.5$ 运行梯度下降。（我们选 $1/(2L)$ 而非 $1/L$，是因为在 $\eta = 1/L$ 处局部收缩因子 $1 - f''(0)\,\eta$ 在原点为零，会掩盖渐近速率。）取 $\eta = 1/(2L)$ 时，二次上界保证每步至少下降 $\tfrac{3}{8L} f'(x_k)^2$，PL 不等式进而将其转化为收缩因子 $1 - \tfrac{3\mu}{4L}$。

<!--en:efad8e5b-->
在 $[-5, 5]$ 上测得的 PL 常数为 $\mu \approx 0.1755$，而 $f''$ 的最小值为 $-4$：该函数非凸却满足 PL。这一窗口已经足够，因为在窗口之外比值 $\tfrac12 f'(x)^2 / f(x)$ 远高于此值并在 $|x| \to \infty$ 时趋于 $2$；练习 :exref:`ex_mdl-convexity-show-that-polyak-ojasiewicz` 证明了这一界。

<!--en:cb1e8a8a-->
代入这一 $\mu$，理论保证的收缩因子约为每步 $0.98$。实测到的最大比值约 $0.978$ 出现在 $x \approx 2.2$ 处，恰好是 $\tfrac12 f'(x)^2/f(x)$ 取得最小值 $\mu$ 的位置，可见此处保证几乎紧贴实际。接近最小值点时，比值稳定在 $0.25$。这一极限来自局部二次近似：在 $0$ 附近，$f \approx \tfrac12 f''(0)\,x^2$（$f''(0) = 8$），每步将 $x$ 乘以 $1 - 8/16 = \tfrac12$，因而关于 $x$ 成二次的损失差距每步乘以 $\tfrac14$。

<!--en:a3c12568-->
PL 条件也可以仅在空间的一部分上成立。对于 $(ab - 1)^2$，梯度满足 $\tfrac12\|\nabla f\|^2 = 2(a^2 + b^2) f$，因此在区域 $\{a^2 + b^2 \ge r^2\}$ 上 PL 以常数 $2r^2$ 成立，而在原点鞍点附近则不存在正常数。对宽网络的理论分析在插值解附近建立了此类局部 PL 不等式 :cite:`Liu.Zhu.Belkin.2022`，这给出了训练损失的收敛速率，但对泛化不做任何承诺。

<!--en:f10c4872-->
### 隐式偏置

<!--en:df0273ff-->
当损失函数拥有许多全局最小值点时——无论是否凸——优化器本身决定了最终会停在其中哪一个：它带有**隐式偏置**。对深度学习而言，这绝非奇闻轶事。权重多于训练样本的网络有无数种方式完美拟合数据，它们的训练损失完全相同，却在未见样本上给出迥异的预测，因此选出哪一个解直接决定了模型的泛化能力。最简单的例子是欠定最小二乘，即样本少于权重且 $\mathbf{X}$ 行满秩。每个梯度 $\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y})$ 都落在 $\mathbf{X}$ 的行空间内，因此从 $\mathbf{w}_0 = \mathbf{0}$ 出发的迭代点永不离开行空间。极限点因而就是行空间中唯一的插值解——即伪逆算出的*最小范数*插值解（:numref:`sec_mdl-svd-low-rank` 的练习 :exref:`ex_mdl-svd-low-rank-ridgeless-gradient-descent`）。对线性可分数据上的逻辑回归，损失根本没有最小值点，但迭代点的方向却收敛到最大间隔超平面，即硬间隔支持向量机的解 :cite:`Soudry.Hoffer.Nacson.ea.2018`（练习 :exref:`ex_mdl-convexity-max-margin-bias`）。最终选出哪个最小值点取决于模型、损失、初值以及更新规则。例如，固定对角预条件子 $\mathbf{D}$ 会导向最小化 $\mathbf{w}^\top\mathbf{D}^{-1}\mathbf{w}$ 而非 $\|\mathbf{w}\|^2$ 的插值解（练习 :exref:`ex_mdl-convexity-implicit-bias-verified`），因此像 Adam（:numref:`sec_adam`）这样的逐坐标步长未必选出与梯度下降相同的解。

<!--en:4557e09f-->
本节的所有结论都假定梯度精确且权重可在整个 $\mathbb{R}^d$ 上自由取值。实际训练使用的是仅在平均意义上正确的小批量梯度（:numref:`sec_mdl-stochastic-gradient-methods`），而被限制在球、单纯形或半空间内的权重向量则需要 :numref:`sec_mdl-constrained-optimization-duality` 中的投影与乘子。

<!--en:30ac03ff-->
## 小结

<!--en:3b1d6e3c-->
凸函数位于其所有弦的下方。对可微函数而言，这等价于位于每条切线的上方；对二阶可微函数而言，等价于 Hessian 矩阵半正定；在尖角处，次梯度取代梯度的角色。因为单个梯度就能处处托住整个函数，驻点必为全局最小值点，下降引理也随之升级为梯度下降的全局速率：光滑凸函数 $f$ 为 $L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2/(2k)$，强凸函数每步收缩 $1 - \mu/L$，约需 $\kappa\log(1/\epsilon)$ 步。Jensen 不等式是期望意义上的弦不等式，直接导出 $D_{\textrm{KL}} \ge 0$。四条封闭法则认证了合页、$\ell_1$ 与逻辑回归损失；log-sum-exp 及随之而来的 softmax 交叉熵之所以为凸，是因为其 Hessian 恰好是协方差矩阵。神经网络损失一般非凸。只要 PL 不等式成立，线性速率便无需凸性仍可保持；而在众多最小值点之间，优化器的动力学将选出其中之一。

<!--en:2294243a-->
## 练习

<!--en:f452c86c-->
1. **范数与最大值的次微分**。根据定义 :eqref:`eq_mdl-opt-subgradient` 计算下列次微分。
    1. 计算每个 $\mathbf{x} \in \mathbb{R}^d$（含 $\mathbf{x} = \mathbf{0}$）处的 $\partial \|\mathbf{x}\|_2$。
    1. 设 $f(\mathbf{x}) = \max_i x_i$，令 $\mathcal{A}(\mathbf{x}) = \{i : x_i = f(\mathbf{x})\}$ 为其活跃坐标集。证明 $\partial f(\mathbf{x})$ 是 $\{\mathbf{e}_i : i \in \mathcal{A}(\mathbf{x})\}$ 的凸包。最大汇聚的反向传播会将传入梯度传递给单个最大输入，即使用该凸包的一个顶点 $\mathbf{e}_i$。设两个或更多输入并列最大，证明沿 $-\mathbf{e}_i$ 迈出一小步并不会降低 $f$。哪些 $\mathbf{g} \in \partial f(\mathbf{x})$ 使 $-\mathbf{g}$ 成为下降方向？其中哪一个使 $f$ 沿 $-\mathbf{g}/\|\mathbf{g}\|$ 的方向导数最负？
    1. 利用 (a) 与最优性准则 $\mathbf{0} \in \partial(\cdot)$，在 $\mathbf{w} \in \mathbb{R}^d$ 上最小化 $\lambda\|\mathbf{w}\|_2 + \tfrac12\|\mathbf{w} - \mathbf{z}\|^2$，即求 $\lambda\|\cdot\|_2$ 的近端算子。将该解的零元素模式与逐坐标软阈值化 $w_i = \mathrm{sign}(z_i)\max(|z_i| - \lambda, 0)$ 比较。当 $\mathbf{w}$ 收集单个隐藏单元的所有输出权重时，这一惩罚项会产生什么效果？
   :exlabel:`ex_mdl-convexity-compute-full-subdifferential-f`

<!--en:ea60ac33-->
1. **凸组合与 Jensen 不等式**。记 $N$ 个点的凸组合为 $\sum_{i=1}^N \theta_i \mathbf{x}_i$，其中 $\theta_i \ge 0$ 且 $\sum_i \theta_i = 1$。
    1. 对 $N$ 归纳证明凸集 $C$ 包含 $C$ 中元素的任意凸组合。这一包含关系补全了 :numref:`subsec_mdl-convex-sets` 中对凸包的刻画。
    1. 将 (a) 应用于凸函数 $f$ 的上方图，导出 Jensen 不等式的有限形式（:eqref:`eq_mdl-opt-jensen-finite`）。
    1. 设 $f$ 二阶可微，在包含均值为 $m$、方差为 $s^2$ 的随机变量 $Z$ 取值的区间上满足 $\alpha \le f'' \le \beta$。证明 Jensen 间隙 $\mathbb{E}[f(Z)] - f(m)$ 介于 $\alpha s^2/2$ 与 $\beta s^2/2$ 之间。在正文的 $Z \in \{0, 2\}$、$f(x) = x^2$ 两点示例（$\alpha = \beta = 2$）上检验该界。再将结论应用于 $f = -\log$，为取值在 $[a, b] \subset (0, \infty)$ 的 $Z$ 界定 $\log \mathbb{E}[Z] - \mathbb{E}[\log Z]$。
   :exlabel:`ex_mdl-convexity-prove-jensen-s-finite`

<!--en:79416eb2-->
1. **最小值点的存在性**。设 $\ell(\mathbf{w}) = \sum_i \log\bigl(1 + e^{-y_i \mathbf{w}^\top \mathbf{x}_i}\bigr)$ 为标签 $y_i \in \{\pm 1\}$ 的逻辑回归损失，$\mathbf{X}$ 为以 $\mathbf{x}_i^\top$ 为行的矩阵。:numref:`subsec_mdl-why-convexity-matters` 的唯一性命题指出，严格凸函数至多有一个最小值点，而具有非空内部的非空闭凸集上的连续强凸函数恰有唯一一个最小值点。
    1. 假设存在某个 $\mathbf{w}$ 使所有 $i$ 满足 $y_i \mathbf{w}^\top \mathbf{x}_i > 0$，即数据可被过原点的超平面线性可分。证明 $\inf_{\mathbf{w}} \ell(\mathbf{w}) = 0$ 且 $\ell$ 没有最小值点。
    1. 证明只要 $\mathbf{X}$ 列满秩，$\ell$ 就严格凸。为何这与 (a) 并不矛盾？
    1. 证明对任意 $\lambda > 0$ 与任意数据集，$\ell(\mathbf{w}) + \tfrac{\lambda}{2}\|\mathbf{w}\|^2$ 均恰有唯一一个最小值点。该惩罚项补上了唯一性命题中的哪条假设？
   :exlabel:`ex_mdl-convexity-minimizer-existence`

<!--en:bedbd322-->
1. **超越凸性的 PL 条件**。研究 $f(x) = x^2 + 3\sin^2 x$ 的代码单元在窗口 $[-5, 5]$ 上测得其 PL 常数 $\mu \approx 0.1755$。
    1. 对 $|x| \ge 5$，分别给出 $|f'(x)|$ 的下界与 $f(x)$ 的上界。由此推出 PL 不等式（:eqref:`eq_mdl-opt-pl`）以窗口上测得的常数在整个 $\mathbb{R}$ 上成立。
    1. 设 $\mathbf{X} \in \mathbb{R}^{n \times d}$（$n < d$）行满秩，令 $f(\mathbf{w}) = \tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$。证明 $f$ 非强凸且有无穷多个最小值点，但以 $\mu = \lambda_{\min}(\mathbf{X}\mathbf{X}^\top)$（$\mathbf{X}\mathbf{X}^\top$ 的最小特征值）满足 PL 不等式。此时取 $\eta = 1/L$ 的梯度下降达到何种线性速率？$L$ 与 $\mathbf{X}\mathbf{X}^\top$ 有何关系？
   :exlabel:`ex_mdl-convexity-show-that-polyak-ojasiewicz`

<!--en:f2de82c9-->
1. [code] **距离的收缩**。● 速率 :eqref:`eq_mdl-opt-rate-strong` 为 $f - f^\star$ 保证了每步因子 $1 - \mu/L$，但速率检验代码单元测得的是 $(1 - \mu/L)^2$。设 $f$ 二阶连续可微且满足 $\mu \mathbf{I} \preceq \nabla^2 f \preceq L \mathbf{I}$，迭代为 $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta \nabla f(\mathbf{x}_k)$。本题用到 :numref:`sec_mdl-gradient-based-optimization` 中的两条事实：二次上界 $f(\mathbf{y}) \le f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \tfrac{L}{2}\|\mathbf{y} - \mathbf{x}\|^2$，以及二次函数上的最佳固定步长 $\eta^\star = 2/(\mu + L)$。
    1. 将梯度写作 $\nabla f(\mathbf{x}_k) = \bar{\mathbf{H}}_k (\mathbf{x}_k - \mathbf{x}^\star)$，其中 $\bar{\mathbf{H}}_k = \int_0^1 \nabla^2 f\bigl(\mathbf{x}^\star + s(\mathbf{x}_k - \mathbf{x}^\star)\bigr)\,ds$。证明

       $$\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| \le \max\bigl(|1 - \eta\mu|,\, |1 - \eta L|\bigr)\, \|\mathbf{x}_k - \mathbf{x}^\star\|.$$

    1. 令 $\eta = 1/L$、$\kappa = L/\mu$。将 (a) 与在 $\mathbf{x}^\star$ 处取值的下界 :eqref:`eq_mdl-opt-strong-convexity` 及二次上界结合，证明 $f(\mathbf{x}_k) - f^\star \le \kappa\,(1 - \mu/L)^{2k}\,(f(\mathbf{x}_0) - f^\star)$。从哪个 $k$ 起这一上界比 :eqref:`eq_mdl-opt-rate-strong` 更强？
    1. 预测速率检验代码单元中的 $\kappa = 10$ 设计在 $\eta^\star = 2/11$ 下 $f - f^\star$ 的单步收缩因子。（提示：两个特征分量都乘以绝对值为 $9/11$ 的数。）修改该代码单元中的步长验证预测，并解释为何与 $\eta = 1/L$ 不同，第一步的比值不再特殊。
   :exlabel:`ex_mdl-convexity-distance-contraction`

<!--en:dd06d228-->
1. **最大值的平滑化**。● 仿射函数的最大值（合页类与最坏情况目标的典型形态）在任意两段打平处都有尖角。对温度 $\tau > 0$ 与 $\mathbf{z} \in \mathbb{R}^m$，令 $\mathrm{lse}_\tau(\mathbf{z}) = \tau\, \mathrm{lse}(\mathbf{z}/\tau)$。这一平滑技术由 :citet:`Nesterov.2005` 提出。
    1. 证明 $\max_j z_j \le \mathrm{lse}(\mathbf{z}) \le \max_j z_j + \log m$，由此推出 $\max_j z_j \le \mathrm{lse}_\tau(\mathbf{z}) \le \max_j z_j + \tau\log m$。
    1. 利用 :eqref:`eq_mdl-opt-lse-hessian`，通过选取合适常数 $c$ 并用 $\mathbb{E}[(v_Y - c)^2]$ 界定 $\textrm{Var}(v_Y)$，证明 $\nabla^2 \mathrm{lse}_\tau(\mathbf{z})$ 的最大特征值不超过 $1/(2\tau)$。该上界能取到吗？
    1. 设 $F(\mathbf{w}) = \max_j (\mathbf{A}\mathbf{w} + \mathbf{r})_j$ 与 $F_\tau(\mathbf{w}) = \mathrm{lse}_\tau(\mathbf{A}\mathbf{w} + \mathbf{r})$，假设 $F_\tau$ 在距 $\mathbf{w}_0$ 不超过 $R$ 处存在最小值点。借助 (b) 证明 $F_\tau$ 对 $L = \|\mathbf{A}\|_2^2/(2\tau)$ 是 $L$-光滑的，且在 $F_\tau$ 上以 $\eta = 1/L$ 运行 $k$ 步梯度下降满足

       $$F(\mathbf{w}_k) - \min F \le \tau \log m + \frac{\|\mathbf{A}\|_2^2 R^2}{4\tau k}.$$

       选择 $\tau$ 使该上界最小，并给出保证精度 $\epsilon$ 所需的步数。若用误差为 $O(LR^2/k^2)$ 的加速方法取代梯度下降，步数如何变化？
   :exlabel:`ex_mdl-convexity-smoothing-maximum`

<!--en:6f2dfe68-->
1. [code] **隐式偏置与优化器**。● :numref:`sec_mdl-svd-low-rank` 的练习 :exref:`ex_mdl-svd-low-rank-ridgeless-gradient-descent` 在纸面上证明了：对行满秩的 $\mathbf{X} \in \mathbb{R}^{n \times d}$（$n < d$），在 $\tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ 上从 $\mathbf{w}_0 = \mathbf{0}$ 出发的梯度下降始终留在 $\mathbf{X}$ 的行空间内，并收敛到最小范数插值解 $\mathbf{X}^+\mathbf{y}$。本题固定起点 $\mathbf{w}_0 = \mathbf{0}$，改变算法。取随机 $4 \times 10$ 方程组，将每种方法的极限及其范数与 `np.linalg.pinv(X) @ y` 对比。
    1. 以 $\eta = 1/\lambda_{\max}(\mathbf{X}^\top \mathbf{X})$ 运行梯度下降，利用投影算子 $\mathbf{I} - \mathbf{X}^+\mathbf{X}$ 追踪 $\mathbf{w}_k$ 正交于行空间的分量范数。
    1. 重球动量更新为 $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\nabla f(\mathbf{w}_k) + \beta(\mathbf{w}_k - \mathbf{w}_{k-1})$。证明其迭代点留在行空间内，并预测极限点。用 (a) 中的步长与 $\beta = 0.9$ 验证预测。
    1. 将更新替换为对角预条件步 $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\, \mathbf{D} \mathbf{X}^\top (\mathbf{X}\mathbf{w}_k - \mathbf{y})$，其中 $\mathbf{D}$ 为对角元素在 $[0.1, 10]$ 上均匀抽取的固定对角矩阵，步长 $\eta = 1/\lambda_{\max}(\mathbf{D}^{1/2} \mathbf{X}^\top \mathbf{X} \mathbf{D}^{1/2})$。通过代换 $\mathbf{u} = \mathbf{D}^{-1/2}\mathbf{w}$ 闭式求出极限，并数值验证。该极限还是最小范数插值解吗？这对像 Adam（:numref:`sec_adam`）这类逐坐标步长形如 $\mathbf{D}$ 的自适应方法的隐式偏置有何启示？
    1. 运行 1000 轮精确循环坐标下降，其中 $\mathbf{A} = \mathbf{X}^\top \mathbf{X}$、$\mathbf{b} = \mathbf{X}^\top \mathbf{y}$，依次对 $j = 1, \ldots, d$ 更新 $w_j \leftarrow (b_j - \sum_{i \ne j} A_{ji} w_i)/A_{jj}$。检查极限点是否插值数据。它是最小范数插值解吗？行空间论证的哪一步失效了？改用均匀随机抽取坐标重复运行三次，极限是否取决于抽样顺序？
   :exlabel:`ex_mdl-convexity-implicit-bias-verified`

<!--en:e208cbb4-->
1. [extended] **梯度下降的最大间隔偏置**。●● 在可被过原点超平面分离的数据上，逻辑回归损失没有最小值点（练习 :exref:`ex_mdl-convexity-minimizer-existence` 的 (a) 小题）。:citet:`Soudry.Hoffer.Nacson.ea.2018` 证明，梯度下降仍会沿确定方向发散：对几乎所有数据集，迭代点满足 $\mathbf{w}_k = \hat{\mathbf{w}} \log k + \boldsymbol{\rho}_k$（$\boldsymbol{\rho}_k$ 有界），其中

   $$\hat{\mathbf{w}} = \mathop{\mathrm{argmin}}_{\mathbf{w}} \|\mathbf{w}\| \quad \textrm{subject to} \quad y_i \mathbf{w}^\top \mathbf{x}_i \ge 1 \textrm{ for all } i$$

   是硬间隔 SVM 的解，间隔为 $\gamma = 1/\|\hat{\mathbf{w}}\|$。向量 $\hat{\mathbf{w}}$ 满足 $\hat{\mathbf{w}} = \sum_i \alpha_i y_i \mathbf{x}_i$（$\alpha_i \ge 0$），除非 $y_i \hat{\mathbf{w}}^\top \mathbf{x}_i = 1$ 否则 $\alpha_i = 0$；取等的样本即支持向量。
    1. 启发式推导该方向。用间隔 $q = y_i \mathbf{w}^\top \mathbf{x}_i$ 中的尾部 $e^{-q}$ 替换逻辑回归损失，并假设 $\mathbf{w}_k = g(k)\,\mathbf{u} + O(1)$（$\|\mathbf{u}\| = 1$ 且 $g(k) \to \infty$）。说明负梯度渐近地是具有最小间隔 $y_i \mathbf{u}^\top \mathbf{x}_i$ 的样本 $y_i\mathbf{x}_i$ 的非负组合，由此推出 $\mathbf{u}$ 正比于 $\hat{\mathbf{w}}$。
    1. 推导增长速率。在梯度流 $\dot{\mathbf{w}} = -\nabla \ell(\mathbf{w})$ 中仅保留支持向量，说明对某常数 $c > 0$ 有 $\dot g \approx c\, e^{-\gamma g}$，进而推出 $\|\mathbf{w}(t)\| \approx \|\hat{\mathbf{w}}\| \log t$。
    1. 取支持向量 $\mathbf{x}_1 = (0.5, 1.5)$ 与 $\mathbf{x}_2 = (1.5, 0.5)$（标签 $+1$）、它们的相反数（标签 $-1$），再加上每类 6 个共 12 个满足 $y_i \hat{\mathbf{w}}^\top \mathbf{x}_i > 1$（$\hat{\mathbf{w}} = (\tfrac12, \tfrac12)$）的随机点。令 $\mathbf{X}$ 为以 $\mathbf{x}_i^\top$ 为行的 $16 \times 2$ 矩阵。在求和逻辑回归损失上从 $\mathbf{w}_0 = \mathbf{0}$ 出发，以 $\eta = 1/\|\mathbf{X}\|_2^2$ 运行 $10^6$ 步梯度下降（向量化 NumPy 仅需数秒）。以对数横轴绘出范数 $\|\mathbf{w}_k\|$、训练损失、$\mathbf{w}_k$ 与 $\hat{\mathbf{w}}$ 的夹角以及间隔差距 $\gamma - \min_i y_i \mathbf{w}_k^\top \mathbf{x}_i / \|\mathbf{w}_k\|$ 随 $k$ 的变化。将 $\|\mathbf{w}_k\|$ 对 $\log k$ 的斜率与 (b) 比较。
    1. 训练误差在前几步就已降为零。在 $k = 10^3$ 到 $k = 10^6$ 之间，间隔差距与训练损失各自按多大因子变化？这一对比对“训练误差一归零就停止训练”的做法有何启示？
   :exlabel:`ex_mdl-convexity-max-margin-bias`

<!--en:aee20456-->
1. **对数配分函数的凸性**。本题将 log-sum-exp 命题推广至 :numref:`sec_mdl-exponential-family` 所依赖的对数配分函数。对有限集 $\mathcal{X}$、权重 $h(x) > 0$、统计量 $\mathbf{T}(x) \in \mathbb{R}^p$ 与自然参数 $\boldsymbol{\eta} \in \mathbb{R}^p$（此处非步长），定义 $A(\boldsymbol{\eta}) = \log\sum_{x \in \mathcal{X}} h(x)\exp(\boldsymbol{\eta}^\top\mathbf{T}(x))$ 与 $p_{\boldsymbol{\eta}}(x) = h(x)\exp(\boldsymbol{\eta}^\top\mathbf{T}(x) - A(\boldsymbol{\eta}))$。
    1. 证明 $\nabla A(\boldsymbol{\eta}) = \mathbb{E}_{\boldsymbol{\eta}}[\mathbf{T}]$ 且 $\nabla^2 A(\boldsymbol{\eta}) = \textrm{Cov}_{\boldsymbol{\eta}}[\mathbf{T}]$，其中期望与协方差均在 $p_{\boldsymbol{\eta}}$ 下取。
    1. 由此推出 $A$ 是凸函数，且它严格凸当且仅当不存在非零 $\mathbf{v}$ 使 $\mathbf{v}^\top\mathbf{T}(x)$ 在 $\mathcal{X}$ 上为常数。
    1. 取 $\mathcal{X} = \{1, \ldots, d\}$、$\mathbf{T}(x) = \mathbf{e}_x$ 与 $h \equiv 1$ 恢复 :eqref:`eq_mdl-opt-lse-hessian`，并指出 $A$ 沿哪个方向平坦。
    1. 对观测值 $x_1, \ldots, x_n$ 及其平均统计量 $\bar{\mathbf{T}} = \tfrac1n\sum_i \mathbf{T}(x_i)$，证明平均负对数似然 $A(\boldsymbol{\eta}) - \boldsymbol{\eta}^\top\bar{\mathbf{T}} - \tfrac1n\sum_i \log h(x_i)$ 关于 $\boldsymbol{\eta}$ 是凸的，且最小值点满足 $\mathbb{E}_{\boldsymbol{\eta}}[\mathbf{T}] = \bar{\mathbf{T}}$（矩匹配）。在 (c) 的 softmax 情形下，为什么当某个类别从未被观测到时不存在最小值点？
   :exlabel:`ex_mdl-convexity-log-partition`

<!--en:0773990d-->
[讨论](https://d2l.discourse.group/t/36830)

<!--en:80446db9-->
凸性<br>**凸集 · 弦、切线与 Hessian · 次梯度 · Jensen 不等式 · 收敛速率 · PL 条件**

<!--en:9cd731ab-->
::: {.slide title="驻点何时是全局最优？"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:fff4d3fb-->
取 $\eta = 1/L$ 的梯度下降能可靠到达 $\nabla f(\mathbf{x}) \approx \mathbf{0}$ 处，牛顿法更快。但仅凭局部驻点无法判断别处是否存在更深的谷底：

<!--en:b07e8d6b-->
- **实验**（$[-1.5, 1.5]$ 上 $500$ 次随机初始化）：在两个一维函数上运行相同的梯度下降（$600$ 步，$\eta = 0.05$）：
  - **二次碗** $f(x) = (x - \tfrac12)^2$：全部运行均收敛到唯一全局最小值 $x^\star = 0.5$。
  - **倾斜双阱** $\phi(x) = (x^2 - 1)^2 + \tfrac12 x$：约 $46\%$ 的运行被困在 $x \approx 0.93$（$\phi \approx 0.48$），比全局最小值 $x \approx -1.06$（$\phi \approx -0.52$）差将近一整单位。

<!--en:3f48f90c-->
- **几何分水岭**：碗函数上任意两点的连弦都在图像上方，而跨过双阱中央隆起的弦会切入曲线下方。

<!--en:ad64379f-->
- **凸性的回报**：在凸函数上，每条切超平面都是目标函数的全局下界——令 $\nabla f(\mathbf{x}^\star) = \mathbf{0}$ 成为全局最优的铁证。

<!--en:b195e95c-->
::: {.slide title="凸集：线段留在集合内部"}

<!--en:a8826c43-->
[凸集]{.kicker}

<!--en:f0dd9e3b-->
若连接集合内任意两点 $\mathbf{x}, \mathbf{y} \in C$ 的线段对所有 $\theta \in [0, 1]$ 均完全留在 $C$ 内，则称 $C \subseteq \mathbb{R}^d$ 为**凸集**：

<!--en:ddf9d996-->
- **非凸反例**：圆环 $\{1 \le \|\mathbf{x}\|_2 \le 2\}$ 包含 $(\pm\tfrac32, 0)$，但其中心点 $\mathbf{0}$ 落在中央空洞中。

<!--en:33ed726c-->
- **三类核心凸集**：
  1. **超平面与半空间**：$\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} = b\}$ 与 $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} \le b\}$（由线性性保证）。
  2. **范数球**：任意范数下的 $\{\mathbf{x} : \|\mathbf{x}\| \le r\}$（由三角不等式与齐次性保证）。
  3. **概率单纯形**：$\Delta = \{\mathbf{p} \succeq \mathbf{0} : \mathbf{1}^\top\mathbf{p} = 1\}$。

<!--en:916d6604-->
::: {.slide title="交集与凸包构造新凸集"}

<!--en:a8826c43-2-->
[凸集]{.kicker}

<!--en:b13e7b3f-->
- **任意交集保持凸性**：若每个 $C_i$ 均为凸集，则 $\bigcap_{i \in \mathcal{I}} C_i$ 必为凸集（例如单纯形 $\Delta$ 与 PSD 锥 $\mathbb{S}_+^d$）。

<!--en:e99a2684-->
- **凸包**（由内向外）：包含 $S$ 的最小凸集是其所有凸组合的集合：
  $$\mathrm{conv}(S) = \left\{\sum_{i=1}^m \theta_i \mathbf{x}_i : \mathbf{x}_i \in S,\; \theta_i \ge 0,\; \sum_{i=1}^m \theta_i = 1\right\}$$

<!--en:e2ff44f4-->
::: {.slide title="零阶判定：弦位于图像上方"}

<!--en:4015f8bd-->
[凸函数]{.kicker}

<!--en:f2ee8071-->
若凸集 $C$ 上的函数 $f : C \to \mathbb{R}$ 的每条弦均位于图像上方或与之重合（$\theta \in [0, 1]$），则称其为**凸函数**：

<!--en:d8437643-->
- **上方图**：$f$ 是凸函数当且仅当 $\mathrm{epi}(f) = \{(\mathbf{x}, t) : t \ge f(\mathbf{x})\}$ 是凸集。

<!--en:02ecbaff-->
- **下水平集**：凸函数的每个下水平集 $\{\mathbf{x} : f(\mathbf{x}) \le c\}$ 均为凸集（但逆命题对 $\sqrt{|x|}$ 不成立）。

<!--en:3fa07f14-->
::: {.slide title="凸函数的每个局部最小值都是全局最小值"}

<!--en:b100cd5e-->
[全局最优性]{.kicker}

<!--en:4ac05efc-->
零阶弦不等式立即排除了虚假局部最小值：

<!--en:b06df74f-->
- **定理**：若 $f$ 在凸集 $C$ 上是凸函数，则 $f$ 在 $C$ 上的每个局部最小值点 $\mathbf{x}^\star$ 都是全局最小值点。

<!--en:d36cceac-->
- **三行证明**：对任意 $\mathbf{y} \in C$ 与充分小的 $\theta > 0$，点 $\mathbf{z}_\theta = (1 - \theta)\mathbf{x}^\star + \theta\mathbf{y}$ 落在 $\mathbf{x}^\star$ 局部最优的邻域内：
  $$f(\mathbf{x}^\star) \le f(\mathbf{z}_\theta) \le (1 - \theta)f(\mathbf{x}^\star) + \theta f(\mathbf{y})$$

<!--en:84c3b383-->
- 两边减去 $(1-\theta)f(\mathbf{x}^\star)$ 并除以 $\theta > 0$，即得对所有 $\mathbf{y} \in C$ 有 $f(\mathbf{x}^\star) \le f(\mathbf{y})$。

<!--en:20076d86-->
::: {.slide title="倾斜双阱上的竞争吸引盆"}

<!--en:b100cd5e-2-->
[全局最优性]{.kicker}

<!--en:f32d4238-->
在 $[-1.5, 1.5]$ 上从 $500$ 个均匀随机起点运行 $600$ 步梯度下降（$\eta = 0.05$），对比 $(x - \tfrac12)^2$ 的单一吸引盆与 $\phi(x) = (x^2 - 1)^2 + \tfrac12 x$ 的两个吸引盆：

<!--en:40b9f993-->
- 分隔 $\phi$ 两个吸引盆的局部最大值是 $\phi'(x) = 4x^3 - 4x + \tfrac12 = 0$ 的中间根 $x_{\max} \approx 0.127$，因此有 $(1.5 - 0.127)/3 \approx 45.8\%$ 的起点落入次优的右侧谷底。

<!--en:4a1cec23-->
::: {.slide title="一阶判定：切线从下方托住 f"}

<!--en:4015f8bd-2-->
[凸函数]{.kicker}

<!--en:76b2b73b-->
当 $f$ 在凸集 $C$ 上可微时，凸性等价于要求任意点 $\mathbf{x} \in C$ 处的切超平面是 $f$ 对所有 $\mathbf{y} \in C$ 的**全局下界**：

<!--en:9744116a-->
- **为何它支撑起优化证明**：在 $\mathbf{x}$ 处算出的*单个*梯度就能在整个定义域上为 $f(\mathbf{y})$ 提供下界。

<!--en:53dacb90-->
- **即时最优凭证**：若 $\nabla f(\mathbf{x}^\star) = \mathbf{0}$，则对所有 $\mathbf{y} \in C$ 有 $f(\mathbf{y}) \ge f(\mathbf{x}^\star) + \mathbf{0}^\top(\mathbf{y} - \mathbf{x}^\star) = f(\mathbf{x}^\star)$。

<!--en:20ee7bd0-->
::: {.slide title="二阶判定：Hessian 矩阵半正定"}

<!--en:4015f8bd-3-->
[凸函数]{.kicker}

<!--en:e89c6ac0-->
当 $f$ 在*开*凸集 $C$ 上二阶可微时，$f$ 是凸函数当且仅当其 Hessian 矩阵处处是半正定的：

<!--en:0f766e7c-->
- **几何解释**：每条一维切片 $g(t) = f(\mathbf{x} + t\mathbf{v})$ 都有非负二阶导数 $g''(0) = \mathbf{v}^\top \nabla^2 f(\mathbf{x})\mathbf{v} \ge 0$，曲面沿所有方向向上弯曲。

<!--en:01ffc71f-->
- **一行认证的主力示例**：
  - *二次函数*：$f(\mathbf{x}) = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x} + \mathbf{b}^\top\mathbf{x}$ 有 $\nabla^2 f(\mathbf{x}) = \mathbf{A}$，因此凸 $\iff \mathbf{A} \succeq \mathbf{0}$。
  - *线性最小二乘*：$f(\mathbf{w}) = \tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ 有 $\nabla^2 f(\mathbf{w}) = \mathbf{X}^\top\mathbf{X}$，且对所有 $\mathbf{v}$ 有 $\mathbf{v}^\top\mathbf{X}^\top\mathbf{X}\mathbf{v} = \|\mathbf{X}\mathbf{v}\|^2 \ge 0$。
  - *标量原子*：$e^x$（$f'' = e^x > 0$）、$x > 0$ 上的 $-\log x$（$f'' = 1/x^2 > 0$）以及 $x > 0$ 上的 $x\log x$（$f'' = 1/x > 0$）。

<!--en:10f50a00-->
::: {.slide title="三种刻画如何互推"}

<!--en:7a33f583-->
[等价性证明]{.kicker}

<!--en:12728b35-->
三种判定定义的是完全相同的光滑函数类：

<!--en:23c30b95-->
- **零阶 $\Rightarrow$ 一阶**：将 $\mathbf{x} + \theta(\mathbf{y} - \mathbf{x})$ 处的弦不等式除以 $\theta$ 并令 $\theta \downarrow 0$。

<!--en:26d83a91-->
- **一阶 $\Rightarrow$ 零阶**：在 $\mathbf{z} = \theta\mathbf{x} + (1-\theta)\mathbf{y}$ 处分别朝 $\mathbf{x}$ 与 $\mathbf{y}$ 套用切线下界，再加权求和。

<!--en:c5b90c0c-->
- **一阶 $\iff$ 二阶**：沿 $\mathbf{x} + t(\mathbf{y}-\mathbf{x})$ 做一维泰勒展开，图像高出切线的差值为 $\tfrac12(\mathbf{y}-\mathbf{x})^\top\nabla^2 f(\mathbf{z}_\tau)(\mathbf{y}-\mathbf{x}) \ge 0$。

<!--en:559519a0-->
::: {.slide title="用代码检验弦、切线与 Hessian"}

<!--en:63718f6d-->
[实验验证]{.kicker}

<!--en:b3fb47aa-->
在 $[-1.5, 1.5]^d$ 上随机采样 $1{,}000$ 对点，分别对最小二乘 $\tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ 与双阱函数 $\phi(x)$ 检验三种条件：

<!--en:ea5f41fe-->
**数值检验的不对称性**：单次为正的弦差或切线差即构成*证伪*双阱函数凸性的完备反例（$\phi''(0) = -4 < 0$），而证明最小二乘凸性必须依赖解析证明 $\mathbf{X}^\top\mathbf{X} \succeq \mathbf{0}$。

<!--en:f4e8803e-->
::: {.slide title="严格凸、强凸与二次地板"}

<!--en:4ee0f87f-->
[强凸性]{.kicker}

<!--en:87a72c3c-->
普通凸甚至严格凸仍允许梯度下降步履维艰的平坦区（如 $f(x) = x^4$ 在 $x = 0$ 处 $f''(0) = 0$）。**$\mu$-强凸性**（$\mu > 0$）要求 $f(\mathbf{x}) - \tfrac{\mu}{2}\|\mathbf{x}\|^2$ 为凸函数：

<!--en:cd37f07f-->
- **矩阵刻画**：对二阶可微 $f$，$\mu$-强凸性成立当且仅当处处有 $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I}$（所有 Hessian 特征值不小于 $\mu$）。

<!--en:ec5e6b50-->
- **存在性与唯一性**：闭凸集上任意连续 $\mu$-强凸函数的下水平集均有界，因此存在*唯一*全局最小值 $\mathbf{x}^\star$。

<!--en:f78a8d75-->
- **权重衰减为何助益优化**：向任意凸损失加上 $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ 会立即使目标变为 $\lambda$-强凸。

<!--en:16d3105b-->
::: {.slide title="曲率夹逼与条件数"}

<!--en:4ee0f87f-2-->
[强凸性]{.kicker}

<!--en:f1ca05d7-->
将 $\mu$-强凸性与 $L$-光滑性结合（$\mu\mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L\mathbf{I}$），可在每一点 $\mathbf{x}$ 将 $f(\mathbf{y})$ 夹在两条相切抛物线之间：

<!--en:92cbef3c-->
- **二次地板**（$\mu$）：
  $$f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x}) + \tfrac{\mu}{2}\|\mathbf{y}-\mathbf{x}\|^2$$

<!--en:8dd0cb9b-->
- **二次天花板**（$L$）：
  $$f(\mathbf{y}) \le f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x}) + \tfrac{L}{2}\|\mathbf{y}-\mathbf{x}\|^2$$

<!--en:16168754-->
- **一般条件数**：$\kappa = L/\mu \ge 1$（右图 $\tfrac12 x^2 + 3\log\cosh x$ 有 $\mu = 1, L = 4 \implies \kappa = 4$）。

<!--en:0f324e80-->
::: {.slide title="次梯度：尖角处的支撑超平面"}

<!--en:50f1e4aa-->
[非光滑凸性]{.kicker}

<!--en:0e1c0b7d-->
$\|\mathbf{x}\|_1$ 与合页损失 $\max(0, 1 - z)$ 等非光滑凸损失存在无梯度的尖角。若向量 $\mathbf{g} \in \mathbb{R}^d$ 对所有 $\mathbf{y}$ 定义一张全局支撑超平面，则称其为 $f$ 在 $\mathbf{x}$ 处的**次梯度**：

<!--en:a940a468-->
- **次微分 $\partial f(\mathbf{x})$**：$\mathbf{x}$ 处全体次梯度的集合（例如 $\partial|x|(0) = [-1, 1]$）。

<!--en:509d0cb4-->
- **普适最优准则**：$\mathbf{x}^\star$ 是 $f$ 的全局最小值点当且仅当 $\mathbf{0} \in \partial f(\mathbf{x}^\star)$。

<!--en:d7b945fa-->
::: {.slide title="Jensen 不等式：凸函数的期望"}

<!--en:fcd9e0bd-->
[凸性的推论]{.kicker}

<!--en:f0f71b66-->
对任意凸函数 $f : C \to \mathbb{R}$ 与均值为 $\mathbf{m} = \mathbb{E}[\mathbf{Z}]$ 的随机向量 $\mathbf{Z} \in C$：

<!--en:0e181874-->
- **三行证明**：取次梯度 $\mathbf{g} \in \partial f(\mathbf{m})$ 得 $f(\mathbf{Z}) \ge f(\mathbf{m}) + \mathbf{g}^\top(\mathbf{Z} - \mathbf{m})$；取期望消去线性项 $\mathbf{g}^\top\mathbb{E}[\mathbf{Z} - \mathbf{m}] = 0$。

<!--en:239bfef5-->
- **严格等号条件**：对严格凸 $f$，等号成立当且仅当 $\mathbf{Z} = \mathbf{m}$ 几乎必然成立。

<!--en:a7b455d2-->
::: {.slide title="Jensen 不等式证明 KL 散度 ≥ 0"}

<!--en:e3be9381-->
[信息论]{.kicker}

<!--en:51b32d5b-->
Jensen 不等式是概率论、统计学与变分推断中诸多基础不等式的基石：

<!--en:284e65a3-->
- **KL 散度非负性**（Gibbs 不等式）：对分布 $p, q$ 与 $R = q(Z)/p(Z)$（$Z \sim p$），对严格凸函数 $-\log$ 应用 Jensen 不等式：
  $$D_{\mathrm{KL}}(p \,\|\, q) = \mathbb{E}_p\big[-\log R\big] \ge -\log\big(\mathbb{E}_p[R]\big) = -\log\sum_x p(x)\frac{q(x)}{p(x)} = -\log 1 = 0$$
  $-\log$ 的严格凸性保证 $D_{\mathrm{KL}}(p \,\|\, q) = 0 \iff R = 1$ 几乎必然 $\iff p = q$。

<!--en:3bf2bb19-->
- **均值不等式**（AM–GM）：对凹函数 $\log$ 应用 Jensen 不等式，得对 $x_i > 0$ 有 $\frac{1}{N}\sum_{i=1}^N x_i \ge \big(\prod_{i=1}^N x_i\big)^{1/N}$。

<!--en:582a684b-->
- **证据下界**（ELBO）：$\log \mathbb{E}_{q(z)}[p(x, z)/q(z)] \ge \mathbb{E}_{q(z)}[\log(p(x, z)/q(z))]$ 支撑了变分自编码器与 EM 算法。

<!--en:96f818c0-->
::: {.slide title="Jensen 不等式与 KL 缩放的蒙特卡罗验证"}

<!--en:e3be9381-2-->
[信息论]{.kicker}

<!--en:d1fb8799-->
从标准正态分布 $Z \sim \mathcal{N}(0, 1)$ 抽取 $10^6$ 个样本，验证了 $f(x) = e^x$ 固定的结构性 Jensen 间隙，而将 $q$ 混入 $p$ 则展示了 KL 散度的二次 $O(\varepsilon^2)$ 收敛：

<!--en:a21b110e-->
- 对 $Z \sim \mathcal{N}(0, 1)$，$\mathbb{E}[e^Z] = e^{1/2} \approx 1.6487 > 1 = e^{\mathbb{E}[Z]}$。

<!--en:542a5403-->
- $\varepsilon$ 每缩小 $10\times$，$D_{\mathrm{KL}}(p \,\|\, (1-\varepsilon)p + \varepsilon q) \approx \frac{\varepsilon^2}{2}\sum_x \frac{(q(x)-p(x))^2}{p(x)}$ 即缩小 $100\times$。

<!--en:780a0661-->
::: {.slide title="为何普通凸性仍会爬行：x² 对 x⁴"}

<!--en:9050d033-->
[收敛速率]{.kicker}

<!--en:e3c6fb43-->
$f(x) = x^2$ 与 $f(x) = x^4$ 均光滑严格凸且有唯一全局最小值 $x^\star = 0$，但仅 $x^2$ 强凸。运行梯度下降（$\eta = 1/8$，$x_0 = 1$）显露巨大速度鸿沟：

<!--en:2796c0b6-->
- 在 $x^2$（$\mu = 2$）上，$x_k = (0.75)^k$ 在 $49$ 步内跌破 $10^{-6}$；在 $x^4$（$f''(0) = 0$）上，收缩因子 $1 - 4\eta x_k^2 \to 1$ 且 $x_k \sim 1/\sqrt{k}$（$f(x_k) \sim 1/k^2$）。

<!--en:165fdd8a-->
::: {.slide title="证明光滑凸梯度下降的 O(1/k) 速率"}

<!--en:92320639-->
[收敛证明]{.kicker}

<!--en:81d7acc1-->
对任意具最小值点 $\mathbf{x}^\star$ 的凸、$L$-光滑函数 $f$，$\eta = 1/L$ 的梯度下降满足：

<!--en:d162cd14-->
- **步骤 1：结合下降引理与切线下界**：因 $f(\mathbf{x}_k) - f^\star \le \nabla f(\mathbf{x}_k)^\top(\mathbf{x}_k - \mathbf{x}^\star)$，
  $$f(\mathbf{x}_{j+1}) - f^\star \le \nabla f(\mathbf{x}_j)^\top(\mathbf{x}_j - \mathbf{x}^\star) - \frac{1}{2L}\|\nabla f(\mathbf{x}_j)\|^2$$

<!--en:34ed45c4-->
- **步骤 2：配方化为距离平方下降**：
  $$f(\mathbf{x}_{j+1}) - f^\star \le \frac{L}{2}\Big(\|\mathbf{x}_j - \mathbf{x}^\star\|^2 - \big\|\mathbf{x}_j - \tfrac{1}{L}\nabla f(\mathbf{x}_j) - \mathbf{x}^\star\big\|^2\Big) = \frac{L}{2}\Big(\|\mathbf{x}_j - \mathbf{x}^\star\|^2 - \|\mathbf{x}_{j+1} - \mathbf{x}^\star\|^2\Big)$$

<!--en:bb5f595e-->
- **步骤 3：对 $j = 0, \ldots, k-1$ 裂项求和**：因 $f(\mathbf{x}_j)$ 单调不增，$k(f(\mathbf{x}_k) - f^\star) \le \sum_{j=0}^{k-1}(f(\mathbf{x}_{j+1}) - f^\star) \le \frac{L}{2}\|\mathbf{x}_0 - \mathbf{x}^\star\|^2$，与维数 $d$ 无关。

<!--en:52dd19f1-->
::: {.slide title="证明强凸下的线性速率"}

<!--en:92320639-2-->
[收敛证明]{.kicker}

<!--en:73099295-->
加入 $\mu$-强凸性将次线性 $O(1/k)$ 速率升级为几何（线性）收敛：

<!--en:ea749ebe-->
- **步骤 1：用次优差距从下方界定梯度范数**：对二次地板 $f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x}) + \tfrac{\mu}{2}\|\mathbf{y}-\mathbf{x}\|^2$ 两边关于 $\mathbf{y}$ 取最小（右端在 $\mathbf{y} = \mathbf{x} - \tfrac{1}{\mu}\nabla f(\mathbf{x})$ 处取最小）：
  $$f^\star \ge f(\mathbf{x}) - \frac{1}{2\mu}\|\nabla f(\mathbf{x})\|^2 \implies \frac12\|\nabla f(\mathbf{x})\|^2 \ge \mu\big(f(\mathbf{x}) - f^\star\big)$$

<!--en:2526f1eb-->
- **步骤 2：代入 $\eta = 1/L$ 处的下降引理**：
  $$f(\mathbf{x}_{k+1}) - f^\star \le \big(f(\mathbf{x}_k) - f^\star\big) - \frac{1}{2L}\|\nabla f(\mathbf{x}_k)\|^2 \le \left(1 - \frac{\mu}{L}\right)\big(f(\mathbf{x}_k) - f^\star\big)$$

<!--en:582851f3-->
- **几何收缩**：展开 $k$ 步得 $f(\mathbf{x}_k) - f^\star \le (1 - 1/\kappa)^k(f(\mathbf{x}_0) - f^\star)$，$O(\kappa \log(1/\epsilon))$ 次迭代即可达到相对精度 $\epsilon$。

<!--en:4d93f125-->
::: {.slide title="测量二次函数上的真实收缩因子"}

<!--en:63718f6d-2-->
[实验验证]{.kicker}

<!--en:2f4003d3-->
在特征值为 $\mu = 1$ 与 $L = 10$（$\kappa = 10$）的最小二乘问题上测试 $\eta = 1/L$ 的梯度下降，可见实际损失差距每步收缩 $(1 - \mu/L)^2 = 0.81$ 而非 $1 - \mu/L = 0.90$：

<!--en:3928dd22-->
- **因子为何平方**：取 $\eta = 1/L$ 时，第一步将陡峭特征向量误差乘以 $1 - L/L = 0$；余下的慢分量距离每步收缩 $1 - \mu/L = 0.9$，因此二次损失差距每步收缩 $(1 - \mu/L)^2 = 0.81$。

<!--en:0c6ba39e-->
::: {.slide title="识别凸损失的四条封闭法则"}

<!--en:1f29e515-->
[凸微积分]{.kicker}

<!--en:8afceaec-->
- **非负和与仿射输入**：$\sum_{i=1}^m w_i f_i(\mathbf{x})$（$w_i \ge 0$）与 $\mathbf{w} \mapsto f(\mathbf{X}\mathbf{w} + \mathbf{b})$ 保持凸性。

<!--en:18639ae6-->
- **逐点最大值**：$\max_i f_i(\mathbf{x})$ 是凸函数，因为 $\mathrm{epi}(\max_i f_i) = \bigcap_i \mathrm{epi}(f_i)$（由此认证合页损失与 $\|\mathbf{w}\|_1$）。

<!--en:b03d5ac7-->
- **单调复合**：当 $g$ 为凸且 $h$ 凸*且单调不减*时，$h(g(\mathbf{x}))$ 为凸（去掉单调性即得到非凸双阱 $(x^2 - 1)^2$）。

<!--en:8d7280ca-->
::: {.slide title="Log-Sum-Exp 与 Softmax 协方差 Hessian"}

<!--en:1f29e515-2-->
[凸微积分]{.kicker}

<!--en:d9ebe4a6-->
对多类交叉熵，$\mathrm{lse}(\mathbf{x}) = \log\sum_{i=1}^d e^{x_i}$ 的梯度为 $\nabla\mathrm{lse}(\mathbf{x}) = \mathbf{s} = \mathrm{softmax}(\mathbf{x})$，其 Hessian 等于由 $Y \sim \mathbf{s}$ 抽取的独热类别向量 $\mathbf{e}_Y$ 的协方差：

<!--en:94281aa2-->
- 因 $v_Y$ 有界，处处有 $\lambda_{\max}(\nabla^2\mathrm{lse}(\mathbf{x})) \le \tfrac12$（$\tfrac12$-光滑），沿 $\mathbf{1}$ 方向曲率为零（平移不变性），且预测自信时曲率趋零。

<!--en:d6629923-->
::: {.slide title="为何深度神经网络是非凸的"}

<!--en:c74a1608-->
[超越凸性]{.kicker}

<!--en:ad1e3d46-->
即便是双权重标量网络 $f(a, b) = (ab - 1)^2$ 也会打破凸性，因为与非仿射内层复合违背了封闭法则：

<!--en:5befc1c4-->
- **非凸最小值点集**：全局最小值点构成双曲线 $\{ab = 1\}$。$(1, 1)$ 与 $(-1, -1)$ 的中点是原点 $(0, 0)$，此处是 $f(0, 0) = 1$、Hessian 特征值为 $\pm 2$ 的鞍点。

<!--en:4dfbf226-->
- **深度网络中的置换对称性**：置换某层 $m$ 个隐藏单元会产生 $m!$ 个损失完全相同的不同参数向量，它们的中点会让隐藏特征塌缩并抬高损失。

<!--en:7339282e-->
::: {.slide title="Polyak–Łojasiewicz 条件与隐式偏置"}

<!--en:c74a1608-2-->
[超越凸性]{.kicker}

<!--en:65b591a7-->
回看强凸性证明：它*仅*用凸性来导出 **Polyak–Łojasiewicz 不等式**（PL 不等式）：

<!--en:48dedfb4-->
- **非凸 PL 地形**：$f(x) = x^2 + 3\sin^2 x$ 有 $f''(x) \in [-4, 8]$（非凸），却满足 $\mu \approx 0.1755$ 的 PL 条件并线性收敛。宽过参数化网络在插值最小值流形附近满足局部 PL 条件，而优化器的**隐式偏置**从中挑出特定解（例如最小 $\ell_2$ 范数或最大间隔）。

<!--en:c812d48e-->
::: {.slide title="概念自测：凸性、速率与次梯度"}

<!--en:26a317d8-->
[概念自测]{.kicker}

<!--en:a36280b3-->
检验对凸性判定、次梯度与收敛速率的掌握：

<!--en:180ee966-->
1. 考虑 $x > 0$ 上的 $f(x) = x\log x$。$f$ 在 $(0, \infty)$ 上是凸的吗？在 $(0, 1]$ 上是 $\mu$-强凸的吗？在 $(0, \infty)$ 上是 $\mu$-强凸的吗？

<!--en:ee1df048-->
2. 合页损失 $f(z) = \max(0, 1 - z)$ 在尖角 $z = 1$ 处的次微分 $\partial f(z)$ 是什么？

<!--en:5a73af4e-->
3. 在 $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ 上取 $\eta = 1/L = 10^{-3}$，按一般上界 $(1 - \mu/L)^k$ 与精确二次速率 $(1 - \mu/L)^{2k}$，将 $f(\mathbf{x}_k) - f^\star$ 缩至原来的 $10^{-6}$ 分别需要多少步？

<!--en:ca5ab381-->
**答案**：**(1)** 因 $f''(x) = 1/x > 0$，$f$ 在 $(0, \infty)$ 上严格凸。在 $(0, 1]$ 上 $f''(x) \ge 1$，因此为 $1$-强凸。在 $(0, \infty)$ 上 $x \to \infty$ 时 $f''(x) = 1/x \to 0$，因此不存在正下界 $\mu > 0$ 能全局界定 $f''(x)$。**(2)** 左导数 $f'_-(1) = -1$、右导数 $f'_+(1) = 0$，因此 $\partial f(1) = [-1, 0]$。**(3)** 一般函数类上界 $(1 - 10^{-3})^k \le 10^{-6}$ 给出 $k \approx 13{,}815$ 步；精确二次收缩 $(1 - 10^{-3})^{2k}$ 将其减半至 $\approx 6{,}908$ 步（而最优步长 $\eta^\star = 2/(\mu+L)$ 再减半至 $3{,}454$ 步）。

<!--en:cb6f66c4-->
::: {.slide title="小结：凸性与优化保证"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:66c27d60-->
| 函数类别 | 数学定义条件 | 最小值点性质 | GD 速率（$\eta = 1/L$） | 典型示例 |

<!--en:ce0bffd7-->
| **凸（$L$-光滑）** | $f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x})$（$\nabla^2 f \succeq \mathbf{0}$） | 局部 = 全局；最小值点集为凸集 | $f(\mathbf{x}_k) - f^\star \le \frac{L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2}{2k}$ | 最小二乘、逻辑回归与 softmax 交叉熵 |

<!--en:6c5c2cde-->
| **严格凸** | $\mathbf{x} \neq \mathbf{y}$ 时严格弦/切线不等式 | 至多一个全局最小值点 | 若 $f''(\mathbf{x}^\star) = 0$ 则次线性（如 $x^4 \sim 1/k^2$） | $x^4$、$e^x$、KL 散度 $D_{\mathrm{KL}}(p \,\|\, q)$ |

<!--en:36cf1f76-->
| **$\mu$-强凸** | $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I} \succ \mathbf{0}$（$\kappa = L/\mu$） | 始终存在唯一全局最小值 $\mathbf{x}^\star$ | $f(\mathbf{x}_k) - f^\star \le (1 - 1/\kappa)^k(f_0 - f^\star)$ | 任意凸损失 + 岭权重衰减 $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ |

<!--en:9812987c-->
| **非光滑凸** | $\mathbf{g} \in \partial f(\mathbf{x})$ 支撑超平面 | $\mathbf{x}^\star$ 最优 $\iff \mathbf{0} \in \partial f(\mathbf{x}^\star)$ | 递减次梯度步下为 $O(1/\sqrt{k})$ | $\ell_1$ 惩罚 $\|\mathbf{w}\|_1$、SVM 合页损失 |

<!--en:90b66439-->
| **非凸 PL** | $\tfrac12\|\nabla f(\mathbf{x})\|^2 \ge \mu(f(\mathbf{x}) - f^\star)$ | 每个驻点均为全局最小值 | $f(\mathbf{x}_k) - f^\star \le (1 - \mu/L)^k(f_0 - f^\star)$ | $x^2 + 3\sin^2 x$；宽插值网络的局部区域 |
